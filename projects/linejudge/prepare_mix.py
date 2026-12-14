"""Match-level real_train / real_holdout split, neighbor extraction, light augmentation, and 25% real mix.

Workflow (fully reproducible from public sources: generate_dataset.py + RacketVision):
1. Stratified match-level split of data_real/real_eval.jsonl (~60% real_train, ~40% real_holdout).
   No (sport, match) appears in both splits. Writes frozen data_real/real_holdout_sha256.json.
2. Grow real_train ONLY (never real_holdout):
   - Extract near-bounce neighbor frames (offsets -2, -1, +1, +2) from train clips using
     real_labels.py's exact strict rules and thresholds (no loosened thresholds).
   - Apply light visual augmentations (crop jitter, slight scale, brightness, JPEG quality)
     to real_train frames only.
3. Build the training mix: 3,000 synthetic train frames + real_train upsampled to ~25%
   (1,000 real examples -> 4,000 total) written to train_mix.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from real_labels import (  # noqa: E402
    MAX_RESID_PX,
    MAX_SHOWN_PX,
    MIN_FIT_SCORE,
    MIN_FRAME_SCORE,
    SPORT_SPECS,
    WINDOW,
    Clip,
    download,
    fit_court,
    frame_court_score,
    interp_candidates,
    is_doubles,
    label_contact,
    make_record,
    near_player,
    read_ball_csv,
    read_interp,
)


def match_key(rec: dict[str, Any]) -> str:
    """Canonical match identifier '<sport>:<match>' from a real_eval record."""
    vid = rec["source"]["video"]  # e.g. tennis/videos/match237_000.mp4
    clip_stem = Path(vid).stem  # match237_000
    match = clip_stem.rsplit("_", 1)[0]
    return f"{rec['sport']}:{match}"


def clip_tuple(rec: dict[str, Any]) -> tuple[str, str, str]:
    """Return (sport, match, rally) from a real_eval record."""
    vid = rec["source"]["video"]
    clip_stem = Path(vid).stem
    match, rally = clip_stem.rsplit("_", 1)
    return rec["sport"], match, rally


def split_real_by_match(
    rows: list[dict[str, Any]],
    holdout_frac: float = 0.40,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic match-level stratified split ensuring holdout has OUT from both sports."""
    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_match[match_key(r)].append(r)

    rng = np.random.default_rng(seed)
    holdout_keys: set[str] = set()
    train_keys: set[str] = set()

    for sport in sorted({r["sport"] for r in rows}):
        sport_matches = sorted(mk for mk in by_match if mk.startswith(f"{sport}:"))
        sport_rows = [r for mk in sport_matches for r in by_match[mk]]
        target_by_cls = {
            cls: max(1, int(round(sum(1 for r in sport_rows if r["ground_truth"] == cls) * holdout_frac)))
            for cls in ("OUT", "REVIEW", "IN")
            if any(r["ground_truth"] == cls for r in sport_rows)
        }
        cur_holdout: Counter[str] = Counter()

        # Assign rarest classes first (OUT -> REVIEW -> IN) at match granularity
        remaining = list(sport_matches)
        rng.shuffle(remaining)

        for cls in ("OUT", "REVIEW", "IN"):
            if cls not in target_by_cls:
                continue
            cls_matches = [mk for mk in remaining if any(r["ground_truth"] == cls for r in by_match[mk])]
            # Sort deterministically by class count desc then name so multi-frame matches are balanced
            cls_matches.sort(key=lambda mk: (-sum(1 for r in by_match[mk] if r["ground_truth"] == cls), mk))
            for mk in cls_matches:
                if mk not in remaining:
                    continue
                cnt = Counter(r["ground_truth"] for r in by_match[mk])
                # Never put ALL matches of a class into holdout if more than 1 match exists
                rem_cls_matches = [m for m in remaining if m != mk and any(r["ground_truth"] == cls for r in by_match[m])]
                already_train_cls = any(
                    any(r["ground_truth"] == cls for r in by_match[m]) for m in train_keys if m.startswith(f"{sport}:")
                )
                if cur_holdout[cls] < target_by_cls[cls] and (rem_cls_matches or already_train_cls):
                    holdout_keys.add(mk)
                    cur_holdout.update(cnt)
                else:
                    train_keys.add(mk)
                remaining.remove(mk)

        for mk in remaining:
            train_keys.add(mk)

    assert holdout_keys.isdisjoint(train_keys), "match overlap between real_train and real_holdout"

    train_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    for r in rows:
        mk = match_key(r)
        rec = dict(r)
        rec["match_key"] = mk
        if mk in holdout_keys:
            rec["split"] = "real_holdout"
            holdout_rows.append(rec)
        else:
            rec["split"] = "real_train"
            train_rows.append(rec)
    return train_rows, holdout_rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_sport: dict[str, dict[str, int]] = {}
    for sp in sorted({r["sport"] for r in rows}):
        sub = [r for r in rows if r["sport"] == sp]
        c = Counter(r["ground_truth"] for r in sub)
        by_sport[sp] = {"total": len(sub), "IN": c["IN"], "OUT": c["OUT"], "REVIEW": c["REVIEW"]}
    tot = Counter(r["ground_truth"] for r in rows)
    return {
        "total": len(rows),
        "matches": len({match_key(r) for r in rows}),
        "labels": {"IN": tot["IN"], "OUT": tot["OUT"], "REVIEW": tot["REVIEW"]},
        "by_sport": by_sport,
    }


def extract_train_neighbors(
    raw_dir: Path,
    train_base_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    offsets: tuple[int, ...] = (-2, -1, 1, 2),
    near_cm: float = 150.0,
    crop: int = 640,
    download_missing: bool = False,
) -> list[dict[str, Any]]:
    """Extract +-1..2 near-bounce neighbor frames from train clips using exact strict label rules."""
    clips_by_sport: dict[str, set[tuple[str, str]]] = defaultdict(set)
    existing_keys: set[tuple[str, str, int]] = set()
    for r in train_base_rows:
        sp, m, ral = clip_tuple(r)
        clips_by_sport[sp].add((m, ral))
        existing_keys.add((sp, f"{m}_{ral}", int(r["source"]["frame_index"])))

    if download_missing:
        for sp, clip_set in clips_by_sport.items():
            download(raw_dir, sorted(clip_set), sport=sp)

    neighbor_recs: list[dict[str, Any]] = []
    for sp, clip_set in sorted(clips_by_sport.items()):
        spec = SPORT_SPECS[sp]
        for match, rally in sorted(clip_set):
            clip_id = f"{match}_{rally}"
            vid = raw_dir / sp / "videos" / f"{clip_id}.mp4"
            csvp = raw_dir / sp / "all" / match / "csv" / f"{rally}_ball.csv"
            ip = raw_dir / sp / "interp_ball" / match / rally / "results.csv"
            if not (vid.exists() and csvp.exists() and ip.exists()):
                continue

            clip = Clip(vid)
            med = clip.median()
            if med is None:
                continue

            def good(ft: dict[str, Any] | None) -> bool:
                return ft is not None and ft["score"] >= MIN_FIT_SCORE and ft["resid_px"] <= MAX_RESID_PX

            fit = fit_court(med, sport=sp)
            if good(fit):
                windows = [(0, clip.n, med, fit)]
            else:
                windows = []
                for lo in range(0, clip.n, WINDOW):
                    wm = clip.median(15, lo, lo + WINDOW - 1)
                    wf = fit_court(wm, sport=sp) if wm is not None else None
                    if good(wf):
                        windows.append((lo, lo + WINDOW, wm, wf))
                clip._pos = -1
            if not windows:
                continue

            doubles = is_doubles(clip, windows[0][2], windows[0][3]["H"], sport=sp)
            pts = read_ball_csv(csvp)
            dense = read_interp(ip)
            seen_first = False
            frames_cache: dict[int, np.ndarray] = {}

            for ct in interp_candidates(dense, pts):
                tr = ct["track"]
                tc = ct["t_contact"]
                win = [w for w in windows if w[0] <= tc - 9 and tc + 9 < w[1]]
                if not win:
                    continue
                _, _, wmed, wfit = win[0]
                H = wfit["H"]
                if spec["skip_first_serve"] and not seen_first:
                    seen_first = True
                    continue
                center_f = int(round(tc))
                trd = {f: (x, y) for f, x, y, _ in tr}

                for df in offsets:
                    nf = center_f + df
                    if (sp, clip_id, nf) in existing_keys:
                        continue
                    if nf not in trd:
                        continue
                    if np.linalg.norm(np.array(trd[nf]) - ct["contact"]) > MAX_SHOWN_PX:
                        continue
                    shown = frames_cache.get(nf)
                    if shown is None:
                        shown = clip.read(nf)
                        if shown is None:
                            continue
                        frames_cache[nf] = shown
                    if near_player(shown, wmed, ct["contact"]):
                        continue
                    if frame_court_score(shown, H, sport=sp) < MIN_FRAME_SCORE:
                        continue
                    lab = label_contact(H, wfit["resid_px"], ct["contact"], np.array(trd[nf]), ct["rms"], doubles, sport=sp)
                    if "skip" in lab or abs(lab["margin_cm"]) > near_cm:
                        continue
                    lab.update(
                        frame=nf,
                        contact_img=[round(float(v), 1) for v in ct["contact"]],
                        ball_img=[round(float(v), 1) for v in trd[nf]],
                        kink_deg=round(ct["angle"], 1),
                        track_rms_px=round(ct["rms"], 2),
                        smooth_rms_px=ct["smooth_rms"],
                        piece_rms_px=ct["piece_rms"],
                        t_contact=round(tc, 2),
                        elong_px=ct["elong"],
                        _frame=shown,
                    )
                    rec = make_record("real_train_nbr", len(neighbor_recs), clip_id, lab, out_dir, crop, sport=sp)
                    rec["split"] = "real_train"
                    rec["match_key"] = f"{sp}:{match}"
                    rec["origin"] = f"neighbor({df:+d})"
                    neighbor_recs.append(rec)
                    existing_keys.add((sp, clip_id, nf))
    return neighbor_recs


def augment_real_train(
    base_and_nbr_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    variants_per_frame: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create light-augmented copies (crop jitter, scale, brightness, JPEG) for real_train ONLY."""
    rng = np.random.default_rng(seed)
    aug_rows: list[dict[str, Any]] = []
    aug_img_dir = out_dir / "images" / "real_train_aug"
    aug_img_dir.mkdir(parents=True, exist_ok=True)

    for rec in base_and_nbr_rows:
        src_img_path = out_dir / rec["image_path"]
        if not src_img_path.exists():
            continue
        img = Image.open(src_img_path).convert("RGB")
        w, h = img.size

        for v in range(variants_per_frame):
            # Light scale (0.90 to 1.00 crop of 640x640 -> zoom 1.00x to 1.11x) + jitter
            frac = float(rng.uniform(0.88, 0.98))
            cw, ch = int(round(w * frac)), int(round(h * frac))
            max_x, max_y = max(0, w - cw), max(0, h - ch)
            x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
            y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
            crop_img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BICUBIC)

            # Light brightness and contrast jitter
            crop_img = ImageEnhance.Brightness(crop_img).enhance(float(rng.uniform(0.86, 1.14)))
            crop_img = ImageEnhance.Contrast(crop_img).enhance(float(rng.uniform(0.90, 1.10)))

            # JPEG quality jitter
            q = int(rng.integers(65, 96))
            buf = io.BytesIO()
            crop_img.save(buf, format="JPEG", quality=q, subsampling="4:2:0")
            data = buf.getvalue()

            sid = f"{rec['id']}_aug{v}"
            rel = f"images/real_train_aug/{sid}.jpg"
            (out_dir / rel).write_bytes(data)

            aug = json.loads(json.dumps(rec))
            aug["id"] = sid
            aug["split"] = "real_train"
            aug["image_path"] = rel
            aug["images"] = [rel]
            aug["image_sha256"] = hashlib.sha256(data).hexdigest()
            aug["jpeg_quality"] = q
            aug["origin"] = f"aug(frac={frac:.2f},q={q})"
            aug_rows.append(aug)
    return aug_rows


def build_training_mix(
    synth_train_rows: list[dict[str, Any]],
    real_train_pool: list[dict[str, Any]],
    *,
    real_fraction: float = 0.25,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Combine all synthetic train rows + upsampled real_train_pool to reach real_fraction (~25%)."""
    if not real_train_pool:
        raise ValueError("real_train_pool is empty")
    n_synth = len(synth_train_rows)
    target_real = int(round(n_synth * real_fraction / (1.0 - real_fraction)))

    rng = np.random.default_rng(seed)
    # Deterministic upsampling with mild class stratification so OUT/REVIEW stay well-represented
    by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in real_train_pool:
        by_cls[r["ground_truth"]].append(r)

    present = [c for c in ("IN", "OUT", "REVIEW") if by_cls[c]]
    # Target balanced-ish weights across classes present in real_train (40% IN / 35% OUT / 25% REVIEW)
    weights = {"IN": 0.40, "OUT": 0.35, "REVIEW": 0.25}
    w_sum = sum(weights[c] for c in present)

    sampled_real: list[dict[str, Any]] = []
    for idx_c, cls in enumerate(present):
        pool = by_cls[cls]
        if idx_c == len(present) - 1:
            n_cls = target_real - len(sampled_real)
        else:
            n_cls = int(round(target_real * (weights[cls] / w_sum)))
        indices = rng.integers(0, len(pool), size=n_cls)
        for k, i in enumerate(indices):
            copy_r = dict(pool[int(i)])
            copy_r["mix_id"] = f"real_mix_{cls}_{k:04d}"
            sampled_real.append(copy_r)

    combined = [dict(r, domain="synthetic") for r in synth_train_rows] + [
        dict(r, domain="real") for r in sampled_real
    ]
    perm = rng.permutation(len(combined))
    return [combined[int(i)] for i in perm]


def materialize_real_images(
    raw_dir: Path,
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    download_missing: bool = False,
) -> int:
    """Reconstruct missing base crops from public RacketVision videos using each row's crop_xywh."""
    missing = [r for r in rows if not (out_dir / r["image_path"]).exists()]
    if not missing:
        return 0
    if download_missing:
        by_sport: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for r in missing:
            sp, m, ral = clip_tuple(r)
            by_sport[sp].add((m, ral))
        for sp, clip_set in by_sport.items():
            download(raw_dir, sorted(clip_set), sport=sp)

    written = 0
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in missing:
        by_vid[r["source"]["video"]].append(r)

    for rel_vid, vrows in sorted(by_vid.items()):
        vid_path = raw_dir / rel_vid
        if not vid_path.exists():
            raise FileNotFoundError(f"Missing RacketVision video: {vid_path}")
        clip = Clip(vid_path)
        for r in vrows:
            fr = clip.read(int(r["source"]["frame_index"]))
            if fr is None:
                raise RuntimeError(f"Could not read frame {r['source']['frame_index']} from {vid_path}")
            x0, y0, cw, ch = [int(v) for v in r["source"]["crop_xywh"]]
            crop_img = fr[y0 : y0 + ch, x0 : x0 + cw]
            ok, buf = cv2.imencode(".jpg", crop_img, [cv2.IMWRITE_JPEG_QUALITY, int(r.get("jpeg_quality", 92))])
            if not ok:
                raise RuntimeError(f"cv2.imencode failed for {r['id']}")
            dst = out_dir / r["image_path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(buf.tobytes())
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-real", type=Path, default=_THIS_DIR / "data_real", help="Directory with real_eval.jsonl")
    ap.add_argument("--out-real", type=Path, default=None, help="Output directory for real images/splits (defaults to --data-real)")
    ap.add_argument("--raw", type=Path, default=None, help="RacketVision raw root for materializing crops and +-1..2 neighbors")
    ap.add_argument("--download-train-clips", action="store_true", help="Download missing train clips from RacketVision")
    ap.add_argument("--materialize-all", action="store_true", help="Materialize missing base images for both train and holdout from --raw")
    ap.add_argument("--holdout-frac", type=float, default=0.40)
    ap.add_argument("--aug-variants", type=int, default=4)
    ap.add_argument("--synth-train", type=Path, default=None, help="Optional synthetic train.jsonl to build train_mix JSONL(s)")
    ap.add_argument("--real-fraction", type=float, default=0.25, help="Single real fraction (used if --real-fractions is unset)")
    ap.add_argument("--real-fractions", type=str, default="", help="Comma-separated named fractions, e.g. mix15:0.15,mix25:0.25,mix40:0.40")
    ap.add_argument("--out-mix", type=Path, default=None, help="Output path for single train_mix.jsonl (or directory for named mixes)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_real = args.out_real or args.data_real
    out_real.mkdir(parents=True, exist_ok=True)

    eval_path = args.data_real / "real_eval.jsonl"
    all_real = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.materialize_all and args.raw is not None:
        n_mat = materialize_real_images(args.raw, all_real, out_real, download_missing=args.download_train_clips)
        print(f"Materialized {n_mat} base real images into {out_real}")

    train_base, holdout_rows = split_real_by_match(all_real, holdout_frac=args.holdout_frac, seed=args.seed)

    # Save frozen real_holdout.jsonl and real_holdout_sha256.json
    holdout_path = out_real / "real_holdout.jsonl"
    with holdout_path.open("w", encoding="utf-8") as f:
        for r in holdout_rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")

    holdout_manifest = {
        "seed": args.seed,
        "holdout_frac": args.holdout_frac,
        "holdout_matches": sorted({match_key(r) for r in holdout_rows}),
        "train_matches": sorted({match_key(r) for r in train_base}),
        "holdout_sha256": sorted(r["image_sha256"] for r in holdout_rows),
        "holdout_summary": summarize_rows(holdout_rows),
        "train_base_summary": summarize_rows(train_base),
    }
    (out_real / "real_holdout_sha256.json").write_text(
        json.dumps(holdout_manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Grow real_train ONLY: neighbors (+-1..2) + light augmentation
    neighbors: list[dict[str, Any]] = []
    if args.raw is not None:
        neighbors = extract_train_neighbors(
            args.raw,
            train_base,
            out_real,
            download_missing=args.download_train_clips,
        )

    base_and_nbr = [dict(r, origin="base") for r in train_base] + neighbors
    aug_rows = augment_real_train(base_and_nbr, out_real, variants_per_frame=args.aug_variants, seed=args.seed)
    real_train_grown = base_and_nbr + aug_rows

    # Verify strict zero match & sha256 overlap before writing
    holdout_m = set(holdout_manifest["holdout_matches"])
    holdout_h = set(holdout_manifest["holdout_sha256"])
    train_m = {match_key(r) for r in real_train_grown}
    train_h = {r["image_sha256"] for r in real_train_grown}
    assert holdout_m.isdisjoint(train_m), f"Match leakage detected: {holdout_m & train_m}"
    assert holdout_h.isdisjoint(train_h), f"Image hash leakage detected: {holdout_h & train_h}"

    grown_path = out_real / "real_train_grown.jsonl"
    with grown_path.open("w", encoding="utf-8") as f:
        for r in real_train_grown:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")

    print("real_holdout:", json.dumps(summarize_rows(holdout_rows)))
    print("real_train (base):", json.dumps(summarize_rows(train_base)))
    print("real_train (neighbors):", json.dumps(summarize_rows(neighbors)))
    print("real_train (grown total):", json.dumps(summarize_rows(real_train_grown)))

    if args.synth_train is not None:
        synth_rows = [json.loads(line) for line in args.synth_train.read_text(encoding="utf-8").splitlines() if line.strip()]
        synth_dir = args.synth_train.parent
        norm_synth = []
        for r in synth_rows:
            nr = dict(r)
            nr["images"] = [str((synth_dir / p).resolve()) for p in r["images"]]
            norm_synth.append(nr)
        norm_real = []
        for r in real_train_grown:
            nr = dict(r)
            nr["images"] = [str((out_real / p).resolve()) for p in r["images"]]
            norm_real.append(nr)

        if args.real_fractions:
            out_dir_mix = args.out_mix or synth_dir
            out_dir_mix.mkdir(parents=True, exist_ok=True)
            for item in args.real_fractions.split(","):
                name, frac_s = item.strip().split(":")
                frac = float(frac_s)
                mix_rows = build_training_mix(norm_synth, norm_real, real_fraction=frac, seed=args.seed)
                out_p = out_dir_mix / f"train_{name}.jsonl"
                with out_p.open("w", encoding="utf-8") as f:
                    for r in mix_rows:
                        f.write(json.dumps(r, ensure_ascii=True) + "\n")
                dom_c = Counter(r["domain"] for r in mix_rows)
                print(f"train_{name} -> {out_p}: total={len(mix_rows)} domains={dict(dom_c)}")
        else:
            mix_rows = build_training_mix(norm_synth, norm_real, real_fraction=args.real_fraction, seed=args.seed)
            out_mix = args.out_mix or (synth_dir / "train_mix.jsonl")
            with out_mix.open("w", encoding="utf-8") as f:
                for r in mix_rows:
                    f.write(json.dumps(r, ensure_ascii=True) + "\n")
            dom_c = Counter(r["domain"] for r in mix_rows)
            print(f"train_mix -> {out_mix}: total={len(mix_rows)} domains={dict(dom_c)}")


if __name__ == "__main__":
    main()
