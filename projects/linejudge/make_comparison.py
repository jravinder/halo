"""Draw five outcome-selected held-out frames beside base and fine-tuned answers.

Selection from all matched eval and shift_eval frames:
  - 4 frames where base is wrong and fine-tuned is right (mixing IN/OUT/REVIEW and both splits)
  - 1 frame where fine-tuned is still wrong (honest miss; prefers a wrong IN/OUT call)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from make_results import SPLITS, load_report

GREEN = "#15803d"
RED = "#b91c1c"
INK = "#1e293b"
MUTED = "#475569"


def _answers(report: dict, split: str) -> dict[str, str]:
    details = report["splits"][split].get("seed_reports")
    if details is None:
        details = [report["splits"][split]["last_seed_detail"]]
    frames = details[0].get("frame_outputs")
    if not frames:
        raise ValueError(f"{split}: eval JSON lacks frame_outputs; rerun eval.py with this version")
    return {frame["id"]: frame["answer"] for frame in frames}


def _parse_answer(raw: str) -> tuple[str, str, str]:
    """Return (call, margin_str, short_reason)."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        short = _shorten(raw or "[empty answer]")
        return "INVALID", "?", short
    if not isinstance(value, dict):
        return "INVALID", "?", _shorten(str(value))
    call = str(value.get("call", "INVALID")).strip().upper() or "INVALID"
    margin = value.get("margin_cm", "?")
    margin_str = f"{margin:+.1f} cm" if isinstance(margin, (int, float)) else f"{margin} cm"
    reason = _shorten(str(value.get("reason", "")))
    return call, margin_str, reason


def _shorten(text: str, max_chars: int = 88) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return ""
    # Take first sentence if concise, then clamp cleanly at a word boundary
    first = re.split(r"(?<=[.!?])\s+", clean, maxsplit=1)[0]
    if len(first) <= max_chars:
        return first
    cut = first[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "..."


def select_examples(base: dict, tuned: dict, data_dir: Path) -> list[dict]:
    """Pick 4 base-wrong/fine-tuned-right frames + 1 honest fine-tuned miss."""
    if base["seeds"] != tuned["seeds"]:
        raise ValueError("base and fine-tuned seed lists differ")

    pool: list[dict] = []
    for split in SPLITS:
        base_answers = _answers(base, split)
        tuned_answers = _answers(tuned, split)
        records = [
            json.loads(line)
            for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for record in records:
            fid = record["id"]
            if fid not in base_answers or fid not in tuned_answers:
                continue
            b_call, b_margin, b_reason = _parse_answer(base_answers[fid])
            t_call, t_margin, t_reason = _parse_answer(tuned_answers[fid])
            gt = str(record["ground_truth"]).strip().upper()
            pool.append(
                {
                    "split": split,
                    "record": record,
                    "gt": gt,
                    "base": {"call": b_call, "margin": b_margin, "reason": b_reason, "ok": b_call == gt},
                    "tuned": {"call": t_call, "margin": t_margin, "reason": t_reason, "ok": t_call == gt},
                }
            )

    if len(pool) < 5:
        raise ValueError(f"fewer than five matched frames across splits ({len(pool)})")

    wins = [item for item in pool if (not item["base"]["ok"]) and item["tuned"]["ok"]]
    misses = [item for item in pool if not item["tuned"]["ok"]]

    chosen: list[dict] = []
    used_ids: set[str] = set()

    def _take(item: dict, role: str) -> None:
        item = {**item, "role": role}
        chosen.append(item)
        used_ids.add(item["record"]["id"])

    # Pick up to 4 wins covering IN, OUT, REVIEW and both eval / shift_eval
    win_targets = [
        ("shift_eval", "IN"),
        ("eval", "OUT"),
        ("eval", "REVIEW"),
        ("shift_eval", "OUT"),
        ("shift_eval", "REVIEW"),
        ("eval", "IN"),
    ]
    for sp, gt in win_targets:
        if len(chosen) >= 4:
            break
        match = next(
            (w for w in wins if w["split"] == sp and w["gt"] == gt and w["record"]["id"] not in used_ids),
            None,
        )
        if match is not None:
            _take(match, "win")

    for w in wins:
        if len(chosen) >= 4:
            break
        if w["record"]["id"] not in used_ids:
            _take(w, "win")

    # Pick 1 honest fine-tuned miss (prefer a wrong IN/OUT call on shift_eval or eval)
    hard_miss = next(
        (
            m
            for m in misses
            if m["record"]["id"] not in used_ids
            and m["gt"] in ("IN", "OUT")
            and m["tuned"]["call"] in ("IN", "OUT")
        ),
        None,
    )
    any_miss = next((m for m in misses if m["record"]["id"] not in used_ids), None)
    if hard_miss is not None:
        _take(hard_miss, "miss")
    elif any_miss is not None:
        _take(any_miss, "miss")

    # Fallback for synthetic oracle tests with fewer than 5 outcome-matched items
    for item in pool:
        if len(chosen) >= 5:
            break
        if item["record"]["id"] not in used_ids:
            _take(item, "extra")

    return chosen[:5]


def save_comparison(base: dict, tuned: dict, data_dir: Path, output: Path) -> list[dict]:
    selected = select_examples(base, tuned, data_dir)
    n_rows = len(selected)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(13.5, 3.35 * n_rows),
        gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]},
        constrained_layout=True,
        facecolor="white",
    )
    if n_rows == 1:
        axes = [axes]

    for row_idx, item in enumerate(selected):
        axis_image, axis_base, axis_tuned = axes[row_idx]
        record = item["record"]
        image_path = data_dir / record["image_path"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as image:
            axis_image.imshow(image.convert("RGB"))

        suffix = " · honest miss" if item["role"] == "miss" else ""
        axis_image.set_title(
            f"{item['split']} · {record['id']} · truth {item['gt']}{suffix}",
            loc="left",
            fontsize=11,
            fontweight="bold",
            color=INK,
            pad=6,
        )
        axis_image.axis("off")

        for axis, col_title, pred in (
            (axis_base, "Base (Muse Glimmer 30B)", item["base"]),
            (axis_tuned, "Fine-tuned (LoRA)", item["tuned"]),
        ):
            axis.axis("off")
            if row_idx == 0:
                axis.set_title(col_title, loc="left", fontsize=11, fontweight="bold", color=MUTED, pad=6)
            status_word = "RIGHT" if pred["ok"] else "WRONG"
            status_color = GREEN if pred["ok"] else RED
            header = f"{pred['call']} ({pred['margin']}) · {status_word}"
            axis.text(
                0.02,
                0.86,
                header,
                va="top",
                ha="left",
                fontsize=11.5,
                fontweight="bold",
                color=status_color,
                transform=axis.transAxes,
            )
            if pred["reason"]:
                axis.text(
                    0.02,
                    0.67,
                    fill(pred["reason"], 36),
                    va="top",
                    ha="left",
                    fontsize=10.5,
                    color=INK,
                    linespacing=1.35,
                    transform=axis.transAxes,
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--fine-tuned", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="directory holding eval JSONL and images")
    parser.add_argument("--out", type=Path, required=True, help="comparison PNG path")
    args = parser.parse_args()
    selected = save_comparison(load_report(args.base), load_report(args.fine_tuned), args.data, args.out)
    for item in selected:
        r = item["record"]
        print(
            f"{item['role']:4s} | {item['split']:10s} | {r['id']:16s} | "
            f"truth={item['gt']:6s} | base={item['base']['call']:6s} | ft={item['tuned']['call']:6s}"
        )


if __name__ == "__main__":
    main()
