"""Build Line Judge result tables and figures from saved evaluation JSON."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLITS = ("eval", "shift_eval")


def load_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if set(report["splits"]) != set(SPLITS):
        raise ValueError(f"{path}: expected eval and shift_eval")
    if not report.get("seeds"):
        raise ValueError(f"{path}: missing seeds")
    return report


def _seed_details(split: dict[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    details = split.get("seed_reports")
    if details is None:
        if len(seeds) != 1:
            raise ValueError("multi-seed report lacks seed_reports; rerun eval.py to retain every seed")
        details = [split["last_seed_detail"]]
    if [detail["seed"] for detail in details] != seeds:
        raise ValueError("seed_reports do not match report seeds")
    return details


def _statistics(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 4),
        "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
    }


def _metrics(detail: dict[str, Any]) -> dict[str, float]:
    overall = detail["overall"]
    confusion = detail["confusion"]
    count = overall["count"]
    if count <= 0 or sum(sum(row.values()) for row in confusion.values()) != count:
        raise ValueError("invalid confusion count")
    wrong = sum(confusion[truth][call] for truth in confusion for call in ("IN", "OUT") if call != truth)
    reviews = sum(row["REVIEW"] for row in confusion.values())
    return {
        "reward": overall["mean_reward"],
        "wrong_call_rate": wrong / count,
        "review_rate": reviews / count,
    }


def build_results(base: dict[str, Any], tuned: dict[str, Any]) -> dict[str, Any]:
    if base["seeds"] != tuned["seeds"]:
        raise ValueError("base and tuned seeds differ")
    if base["model"] != tuned["model"]:
        raise ValueError("base and tuned model IDs differ")
    seeds = base["seeds"]
    result: dict[str, Any] = {"model": base["model"], "seeds": seeds, "splits": {}}
    combined: dict[str, list[float]] = {"base": [], "fine_tuned": []}
    for split_name in SPLITS:
        split_out = {}
        for label, report in (("base", base), ("fine_tuned", tuned)):
            details = _seed_details(report["splits"][split_name], seeds)
            values = [_metrics(detail) for detail in details]
            split_out[label] = {key: _statistics([value[key] for value in values]) for key in values[0]}
            split_out[label]["frames_per_seed"] = details[0]["overall"]["count"]
            if any(detail["overall"]["count"] != details[0]["overall"]["count"] for detail in details):
                raise ValueError("frame counts differ between seeds")
            combined[label].append(split_out[label]["reward"]["mean"])
        if split_out["base"]["frames_per_seed"] != split_out["fine_tuned"]["frames_per_seed"]:
            raise ValueError("base and tuned frame counts differ")
        result["splits"][split_name] = split_out
    result["combined_reward"] = {label: round(statistics.mean(values), 4) for label, values in combined.items()}
    return result


def save_chart(result: dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    labels = ("Base", "Fine-tuned")
    colors = ("#687786", "#227d73")
    for axis, (key, title) in zip(
        axes,
        (("reward", "Mean reward"), ("wrong_call_rate", "Wrong-call rate"), ("review_rate", "REVIEW rate")),
    ):
        for index, split in enumerate(SPLITS):
            for model_index, model in enumerate(("base", "fine_tuned")):
                metric = result["splits"][split][model][key]
                x = index * 3 + model_index
                axis.bar(x, metric["mean"], color=colors[model_index], width=0.8)
                if metric["std"] > 0:
                    axis.errorbar(x, metric["mean"], yerr=metric["std"], color="#27313a", capsize=3)
        axis.set_title(title)
        axis.set_xticks((0.5, 3.5), ("Eval", "Shift eval"))
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        if key != "reward":
            axis.set_ylim(bottom=0)
    from matplotlib.patches import Patch

    handles = [Patch(color=color, label=label) for color, label in zip(colors, labels)]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="eval.py base JSON")
    parser.add_argument("--fine-tuned", type=Path, required=True, help="eval.py adapter JSON")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args()
    result = build_results(load_report(args.base), load_report(args.fine_tuned))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    save_chart(result, args.out / "metrics.png")
    print("result:")
    print(f"  baseline: {result['combined_reward']['base']}")
    print(f"  value: {result['combined_reward']['fine_tuned']}")
    print(f"  repeats: {len(result['seeds'])}")
    print("  points: []")


if __name__ == "__main__":
    main()
