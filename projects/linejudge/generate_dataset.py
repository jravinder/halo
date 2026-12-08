"""Dataset generator for Line Judge.

Generates synthetic single-frame court line-call datasets across tennis,
pickleball, and badminton:
  - train:      3,000 frames (4 cameras, seen palettes)
  - eval:         300 frames (new seeds, same cameras and palettes)
  - shift_eval:   300 frames (new seeds, unseen court palettes + unseen low oblique camera)

Verifies zero overlap across splits by both image SHA-256 hash and canonical
parameter tuple.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Allow running both as `python projects/linejudge/generate_dataset.py` and as a module
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from render import (  # noqa: E402
    SHIFT_CAMERAS,
    SPORTS,
    TRAIN_CAMERAS,
    render_scene,
    sample_scene_params,
)

SYSTEM_PROMPT = (
    "You are a calibrated line judge for court sports (tennis, pickleball, badminton). "
    "A ball or shuttlecock touching any part of the boundary line is IN. "
    "The perpendicular interior court line extends only into the IN-bounds side. "
    "Respond ONLY with valid JSON: "
    '{"call": "IN|OUT|REVIEW", "margin_cm": <number>, "reason": "<one sentence>"}. '
    "Positive margin_cm means inside or touching the line; negative means outside. "
    "Return REVIEW whenever motion blur, viewing angle, or pixel resolution makes the contact edge unresolvable."
)

USER_PROMPT_TEMPLATE = (
    "Sport: {sport}. Call whether the {object_name} is IN, OUT, or REVIEW from this single frame, "
    "estimate signed margin_cm from the outer edge of the boundary line, and give a one-sentence reason in JSON."
)


def build_prompt(sport: str) -> str:
    obj = "shuttlecock" if sport == "badminton" else "ball"
    return USER_PROMPT_TEMPLATE.format(sport=sport, object_name=obj)


def build_reason(meta: dict[str, Any]) -> str:
    """Build a visible-evidence-only one-sentence reason (no hidden threshold or exact margin)."""
    obj = "shuttlecock" if meta["sport"] == "badminton" else "ball"
    gt = meta["ground_truth"]
    cam = meta["camera"].replace("_", " ")
    blur_px = float(meta["blur_px"])

    if gt == "IN":
        if meta["margin_cm"] <= meta["line_width_cm"] + meta["contact_radius_cm"]:
            return (
                f"From this {cam} view, the {obj} contact patch clearly touches the boundary line "
                f"on the in-bounds side marked by the interior court line."
            )
        return (
            f"From this {cam} view, the {obj} lands clearly inside the playing court past the "
            f"boundary line on the interior-line side."
        )
    if gt == "OUT":
        return (
            f"From this {cam} view, a clear gap of apron surface separates the {obj} contact patch "
            f"from the outer edge of the boundary line."
        )
    # REVIEW
    if blur_px >= 3.0:
        return (
            f"Motion blur across the {obj} edge from this {cam} view prevents confirming whether "
            f"the contact patch touches the outer edge of the line."
        )
    return (
        f"The {obj} sits right on the outer edge of the line from this {cam} angle, and the "
        f"frame lacks the resolution to separate a line touch from a narrow miss."
    )


def quantize_target_margin(margin_cm: float, ground_truth: str) -> float:
    """Round target margin to 0.5 cm on clear frames and 0.1 cm on REVIEW frames."""
    if ground_truth == "REVIEW":
        return round(float(margin_cm), 1)
    return round(float(margin_cm) * 2.0) / 2.0


def _generate_one(task: tuple[str, int, int, str, str, str, bool, str]) -> dict[str, Any]:
    split, idx, seed, sport, camera, target_class, shift, out_dir_str = task
    out_dir = Path(out_dir_str)
    params = sample_scene_params(
        seed=seed,
        sport=sport,
        camera=camera,
        target_class=target_class,
        shift=shift,
    )
    jpeg_bytes, meta = render_scene(params)

    sample_id = f"{split}_{idx:05d}"
    rel_img = f"images/{split}/{sample_id}.jpg"
    img_path = out_dir / rel_img
    img_path.write_bytes(jpeg_bytes)

    user_prompt = build_prompt(meta["sport"])
    reason = build_reason(meta)
    target_obj = {
        "call": meta["ground_truth"],
        "margin_cm": quantize_target_margin(meta["margin_cm"], meta["ground_truth"]),
        "reason": reason,
    }
    target_json = json.dumps(target_obj, ensure_ascii=True)

    record = {
        "id": sample_id,
        "split": split,
        "image_path": rel_img,
        "image_sha256": meta["image_sha256"],
        "param_tuple": meta["param_tuple"],
        "sport": meta["sport"],
        "camera": meta["camera"],
        "palette_name": meta["palette_name"],
        "width": meta["width"],
        "height": meta["height"],
        "line_width_cm": round(float(meta["line_width_cm"]), 3),
        "ball_radius_cm": round(float(meta["ball_radius_cm"]), 3),
        "contact_radius_cm": round(float(meta["contact_radius_cm"]), 3),
        "margin_cm": meta["margin_cm"],
        "cm_per_px": meta["cm_per_px"],
        "blur_px": round(float(meta["blur_px"]), 3),
        "blur_width_cm": meta["blur_width_cm"],
        "threshold_cm": meta["threshold_cm"],
        "jpeg_quality": meta["jpeg_quality"],
        "shadow_strength": round(float(meta["shadow_strength"]), 3),
        "occlusion_type": meta["occlusion_type"],
        "ground_truth": meta["ground_truth"],
        "is_clear": meta["is_clear"],
        "prompt": user_prompt,
        "target_json": target_json,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target_json}],
            },
        ],
        "images": [rel_img],
    }
    return record


def _plan_split(split: str, count: int, seed_start: int, shift: bool, out_dir: Path) -> list[tuple[Any, ...]]:
    cam_pool = SHIFT_CAMERAS if shift else TRAIN_CAMERAS
    # 40% IN / 35% OUT / 25% REVIEW (8 IN, 7 OUT, 5 REVIEW per 20 frames)
    class_cycle = [
        "IN", "OUT", "REVIEW", "IN", "OUT",
        "IN", "OUT", "REVIEW", "IN", "OUT",
        "IN", "REVIEW", "OUT", "IN", "OUT",
        "REVIEW", "IN", "OUT", "IN", "REVIEW",
    ]
    tasks = []
    for i in range(count):
        seed = seed_start + i
        sport = SPORTS[i % len(SPORTS)]
        camera = cam_pool[(i // len(SPORTS)) % len(cam_pool)]
        target_class = class_cycle[i % len(class_cycle)]
        tasks.append((split, i, seed, sport, camera, target_class, shift, str(out_dir)))
    return tasks


def check_zero_overlap(splits_records: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    """Check cross-split overlap by image SHA-256 and canonical param_tuple."""
    split_names = list(splits_records.keys())
    hashes: dict[str, set[str]] = {
        s: {r["image_sha256"] for r in recs} for s, recs in splits_records.items()
    }
    tuples: dict[str, set[tuple[Any, ...]]] = {
        s: {tuple(r["param_tuple"]) for r in recs} for s, recs in splits_records.items()
    }

    overlaps: dict[str, int] = {}
    total_overlap = 0
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            h_ov = len(hashes[a] & hashes[b])
            t_ov = len(tuples[a] & tuples[b])
            overlaps[f"{a}_vs_{b}_image_hash"] = h_ov
            overlaps[f"{a}_vs_{b}_param_tuple"] = t_ov
            total_overlap += h_ov + t_ov
    overlaps["total_overlap"] = total_overlap
    return overlaps


def generate_dataset(
    out_dir: Path,
    train_n: int = 3000,
    eval_n: int = 300,
    shift_n: int = 300,
    workers: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "eval", "shift_eval"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[Any, ...]] = []
    tasks.extend(_plan_split("train", train_n, 100_000, False, out_dir))
    tasks.extend(_plan_split("eval", eval_n, 200_000, False, out_dir))
    tasks.extend(_plan_split("shift_eval", shift_n, 300_000, True, out_dir))

    n_workers = workers if workers is not None else max(1, min(8, os.cpu_count() or 1))
    records_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "eval": [], "shift_eval": []}

    if n_workers == 1:
        results = [_generate_one(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_generate_one, tasks, chunksize=16))

    for rec in results:
        records_by_split[rec["split"]].append(rec)

    for split, recs in records_by_split.items():
        recs.sort(key=lambda r: r["id"])
        jsonl_path = out_dir / f"{split}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=True) + "\n")

    overlaps = check_zero_overlap(records_by_split)
    elapsed = round(time.perf_counter() - t0, 2)

    stats: dict[str, Any] = {}
    for split, recs in records_by_split.items():
        stats[split] = {
            "count": len(recs),
            "classes": dict(Counter(r["ground_truth"] for r in recs)),
            "sports": dict(Counter(r["sport"] for r in recs)),
            "cameras": dict(Counter(r["camera"] for r in recs)),
        }

    manifest = {
        "splits": stats,
        "overlap": overlaps,
        "elapsed_sec": elapsed,
        "workers": n_workers,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if overlaps["total_overlap"] != 0:
        raise RuntimeError(f"Non-zero split overlap detected: {overlaps}")

    return manifest


def render_contact_sheet(out_path: Path) -> Path:
    """Render a 24-frame (6x4) labeled contact sheet covering all sports, cameras, and shift-eval."""
    import io
    from PIL import Image, ImageDraw, ImageFont

    # 4 rows x 6 cols:
    # Row 0: Tennis (train/eval cameras) — 2 IN, 2 OUT, 2 REVIEW
    # Row 1: Pickleball (train/eval cameras) — 2 IN, 2 OUT, 2 REVIEW
    # Row 2: Badminton (train/eval cameras) — 2 IN, 2 OUT, 2 REVIEW
    # Row 3: Shift-eval (unseen palettes + low oblique camera) — 2 IN, 2 OUT, 2 REVIEW across 3 sports
    specs = [
        # Row 0: Tennis
        ("tennis", "top_down", "IN", False, 91001),
        ("tennis", "oblique_corner", "IN", False, 91002),
        ("tennis", "oblique_baseline", "OUT", False, 91003),
        ("tennis", "oblique_sideline", "OUT", False, 91004),
        ("tennis", "top_down", "REVIEW", False, 91005),
        ("tennis", "oblique_corner", "REVIEW", False, 91006),
        # Row 1: Pickleball
        ("pickleball", "top_down", "IN", False, 92001),
        ("pickleball", "oblique_sideline", "IN", False, 92002),
        ("pickleball", "oblique_corner", "OUT", False, 92003),
        ("pickleball", "oblique_baseline", "OUT", False, 92004),
        ("pickleball", "oblique_sideline", "REVIEW", False, 92005),
        ("pickleball", "oblique_baseline", "REVIEW", False, 92006),
        # Row 2: Badminton
        ("badminton", "top_down", "IN", False, 93001),
        ("badminton", "oblique_baseline", "IN", False, 93002),
        ("badminton", "top_down", "OUT", False, 93003),
        ("badminton", "oblique_corner", "OUT", False, 93004),
        ("badminton", "oblique_corner", "REVIEW", False, 93005),
        ("badminton", "oblique_sideline", "REVIEW", False, 93006),
        # Row 3: Shift-eval (unseen palettes + unseen low oblique camera)
        ("tennis", "oblique_low_wide", "IN", True, 94001),
        ("pickleball", "oblique_low_wide", "IN", True, 94002),
        ("badminton", "oblique_low_wide", "OUT", True, 94003),
        ("tennis", "oblique_low_wide", "OUT", True, 94004),
        ("pickleball", "oblique_low_wide", "REVIEW", True, 94005),
        ("badminton", "oblique_low_wide", "REVIEW", True, 94006),
    ]

    cols, rows = 6, 4
    tile_w, tile_h = 300, 225
    label_h = 46
    pad = 12
    title_h = 52

    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = title_h + pad + rows * (tile_h + label_h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (247, 246, 242))
    draw = ImageDraw.Draw(sheet)

    def _load_font(size: int):
        for candidate in (
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ):
            if Path(candidate).exists():
                try:
                    return ImageFont.truetype(candidate, size=size)
                except OSError:
                    pass
        return ImageFont.load_default()

    font_title = _load_font(20)
    font_badge = _load_font(13)
    font_meta = _load_font(12)

    draw.text(
        (pad, 14),
        "Line Judge: 24 Synthetic Contact Sheet Frames (Rows 1-3: Tennis / Pickleball / Badminton; Row 4: Shift-Eval Unseen Palettes & Low Camera)",
        fill=(28, 30, 34),
        font=font_title,
    )

    badge_colors = {
        "IN": ((28, 128, 72), (255, 255, 255)),
        "OUT": ((184, 52, 48), (255, 255, 255)),
        "REVIEW": ((188, 124, 24), (255, 255, 255)),
    }

    for idx, (sport, camera, target_class, shift, seed) in enumerate(specs):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = title_h + pad + r * (tile_h + label_h + pad)

        params = sample_scene_params(
            seed=seed,
            sport=sport,
            camera=camera,
            target_class=target_class,
            shift=shift,
        )
        jpeg_bytes, meta = render_scene(params)
        frame = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        frame = frame.resize((tile_w, tile_h), Image.Resampling.LANCZOS)

        # Card container with 1px neutral hairline border
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile_w, y0 + tile_h + label_h], fill=(255, 255, 255), outline=(212, 210, 204), width=1)
        sheet.paste(frame, (x0, y0))

        # Label area below frame
        ly = y0 + tile_h + 6
        gt = meta["ground_truth"]
        bg_c, fg_c = badge_colors[gt]
        badge_w = 62 if gt == "REVIEW" else 42
        draw.rounded_rectangle([x0 + 6, ly, x0 + 6 + badge_w, ly + 18], radius=3, fill=bg_c)
        draw.text((x0 + 12, ly + 2), gt, fill=fg_c, font=font_badge)

        tag = "SHIFT " if shift else ""
        cam_short = camera.replace("oblique_", "obl_").replace("top_down", "top")
        draw.text(
            (x0 + 12 + badge_w, ly + 2),
            f"{tag}{sport} · {cam_short}",
            fill=(34, 36, 40),
            font=font_meta,
        )
        draw.text(
            (x0 + 6, ly + 22),
            f"margin={meta['margin_cm']:+.2f} cm | thresh={meta['threshold_cm']:.2f} cm | blur={meta['blur_px']:.1f}px",
            fill=(96, 98, 104),
            font=font_meta,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Line Judge dataset.")
    parser.add_argument("--out", type=Path, default=Path("projects/linejudge/data"), help="Output directory")
    parser.add_argument("--train-n", type=int, default=3000, help="Number of training frames")
    parser.add_argument("--eval-n", type=int, default=300, help="Number of eval frames")
    parser.add_argument("--shift-n", type=int, default=300, help="Number of shift-eval frames")
    parser.add_argument("--workers", type=int, default=None, help="Worker processes (default: auto)")
    parser.add_argument(
        "--contact-sheet",
        type=Path,
        default=None,
        help="Optional path to render the 24-frame contact_sheet.png (skips full dataset if --only-contact-sheet)",
    )
    parser.add_argument(
        "--only-contact-sheet",
        action="store_true",
        help="Only render the 24-frame contact sheet without regenerating the full dataset",
    )
    args = parser.parse_args()

    if args.contact_sheet is not None:
        sheet_path = render_contact_sheet(args.contact_sheet)
        print(f"Rendered 24-frame contact sheet -> {sheet_path}")
        if args.only_contact_sheet:
            return

    manifest = generate_dataset(
        out_dir=args.out,
        train_n=args.train_n,
        eval_n=args.eval_n,
        shift_n=args.shift_n,
        workers=args.workers,
    )
    print(f"Generated dataset in {manifest['elapsed_sec']}s -> {args.out}")
    for split, info in manifest["splits"].items():
        print(f"  {split}: {info['count']} frames | classes={info['classes']}")
    print(f"Overlap check: {manifest['overlap']['total_overlap']}")


if __name__ == "__main__":
    main()
