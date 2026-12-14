"""Rebuild the 25% real training mix (prepare_mix.build_training_mix, seed 42) and pack a
label manifest + images for the small-model baseline. Images stay under the gitignored data/ folder.

The grown real_train pool (base + neighbors + aug, 715 rows) already exists in data_real/; rerunning
prepare_mix.py would rewrite data_real/, so this calls the same build_training_mix() on that frozen pool.
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from prepare_mix import build_training_mix  # noqa: E402

DATA = ROOT / "data"
REAL = ROOT / "data_real"
OUT = DATA / "baseline_small"  # gitignored


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main() -> None:
    synth = load(DATA / "train.jsonl")
    real = load(REAL / "real_train_grown.jsonl")
    norm_synth = [dict(r, images=[str((DATA / p).resolve()) for p in r["images"]]) for r in synth]
    norm_real = [dict(r, images=[str((REAL / p).resolve()) for p in r["images"]]) for r in real]
    mix = build_training_mix(norm_synth, norm_real, real_fraction=0.25, seed=42)
    print("train_mix25:", len(mix), Counter(r["domain"] for r in mix), Counter(r["ground_truth"] for r in mix))

    img_dir = OUT / "images"
    if OUT.exists():
        shutil.rmtree(OUT)
    img_dir.mkdir(parents=True)
    copied: dict[str, str] = {}

    def pack(src: str) -> str:
        if src not in copied:
            name = f"{len(copied):05d}{Path(src).suffix}"
            shutil.copy2(src, img_dir / name)
            copied[src] = f"images/{name}"
        return copied[src]

    keep = ("id", "ground_truth", "margin_cm", "sport", "camera", "domain", "mix_id")
    splits = {
        "train_mix25": [(r, r["images"][0]) for r in mix],
        "eval": [(r, str(DATA / r["image_path"])) for r in load(DATA / "eval.jsonl")],
        "shift_eval": [(r, str(DATA / r["image_path"])) for r in load(DATA / "shift_eval.jsonl")],
        "real_holdout": [(r, str(REAL / r["image_path"])) for r in load(REAL / "real_holdout.jsonl")],
    }
    for name, rows in splits.items():
        with (OUT / f"{name}.jsonl").open("w") as f:
            for r, src in rows:
                o = {k: r[k] for k in keep if k in r}
                o["file"] = pack(src)
                o["src"] = src
                f.write(json.dumps(o) + "\n")
        print(name, len(rows), Counter(r["ground_truth"] for r, _ in rows), Counter(r.get("sport") for r, _ in rows))
    print("unique images packed:", len(copied))


if __name__ == "__main__":
    main()
