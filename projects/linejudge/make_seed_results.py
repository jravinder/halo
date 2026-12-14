"""Build results/seeds.json and space/seeds.png for the 25% real-mix adapter (3 training seeds) vs the base model.

Inputs are the eval reports in results/modal/ (copied from the Modal volume `eval/` folder).
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
M = HERE / "results" / "modal"
RUNS = {
    "base": {"eval": "baseline_eval.json", "shift_eval": "baseline_shift_eval.json", "real_holdout": "baseline_real_holdout.json"},
    "seed 42": {"eval": "sft_lora_mix25_both.json", "shift_eval": "sft_lora_mix25_both.json", "real_holdout": "sft_lora_mix25_real_holdout.json"},
    "seed 43": {"eval": "mix25_s43_both_lora.json", "shift_eval": "mix25_s43_both_lora.json", "real_holdout": "mix25_s43_real_holdout_lora.json"},
    "seed 44": {"eval": "mix25_s44_both_lora.json", "shift_eval": "mix25_s44_both_lora.json", "real_holdout": "mix25_s44_real_holdout_lora.json"},
}


def metrics(path: str, split: str) -> dict:
    d = json.loads((M / path).read_text())["splits"][split]["last_seed_detail"]
    c, n = d["confusion"], d["overall"]["count"]
    clear = [t for t in c if t != "REVIEW"]
    return {
        "frames": n,
        "reward": round(d["overall"]["mean_reward"], 4),
        "balanced_accuracy": round(statistics.mean(c[t][t] / sum(c[t].values()) for t in c), 4),
        "right_calls": sum(c[t][t] for t in clear),
        "clear_frames": sum(sum(c[t].values()) for t in clear),
        "wrong_calls": sum(c[t][k] for t in c for k in ("IN", "OUT") if k != t),
        "reviews": sum(row["REVIEW"] for row in c.values()),
        "confusion": c,
    }


def main() -> None:
    res = {run: {sp: metrics(f, sp) for sp, f in files.items()} for run, files in RUNS.items()}
    (HERE / "results" / "seeds.json").write_text(json.dumps(res, indent=1))
    seeds = [r for r in res if r != "base"]
    blue, grey, red = "#2f5f8f", "#9aa3a8", "#b4483c"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), dpi=170, gridspec_kw={"width_ratios": [1, 1.25]})

    # Left: wrong IN/OUT calls on synthetic frames.
    a = ax[0]
    for i, sp in enumerate(("eval", "shift_eval")):
        base = res["base"][sp]["wrong_calls"] / res["base"][sp]["frames"] * 100
        vals = [res[s][sp]["wrong_calls"] / res[s][sp]["frames"] * 100 for s in seeds]
        a.bar(i - 0.18, base, 0.34, color=grey)
        a.bar(i + 0.18, statistics.mean(vals), 0.34, color=blue)
        a.scatter([i + 0.18] * 3, vals, color="white", edgecolor=blue, zorder=3, s=18)
        a.text(i - 0.18, base + 0.8, f"{base:.0f}%", ha="center", fontsize=10)
        a.text(i + 0.18, max(vals) + 0.8, f"{statistics.mean(vals):.1f}%", ha="center", fontsize=10, color=blue)
    a.set_xticks([0, 1], ["Synthetic eval\n300 frames", "Shifted camera + colors\n300 frames"])
    a.set_ylabel("Wrong IN/OUT calls")
    a.set_title("Wrong calls on synthetic frames", loc="left", fontsize=11)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=grey), plt.Rectangle((0, 0), 1, 1, color=blue)],
             labels=["Base model", "Line Judge (mean of 3 seeds, dots = seeds)"], frameon=False, fontsize=8.5, loc="upper right")

    # Right: what each model did on the 22 clear real frames + 6 REVIEW frames.
    a = ax[1]
    rows = ["base"] + seeds
    for y, r in enumerate(rows):
        m = res[r]["real_holdout"]
        right, wrong, n = m["right_calls"], m["wrong_calls"], m["frames"]
        rev = n - right - wrong
        a.barh(y, right, color=blue); a.barh(y, rev, left=right, color=grey); a.barh(y, wrong, left=right + rev, color=red)
        a.text(right / 2, y, str(right), color="white", ha="center", va="center", fontsize=10)
        a.text(right + rev / 2, y, str(rev), ha="center", va="center", fontsize=10)
        if wrong:
            a.text(right + rev + wrong / 2, y, str(wrong), color="white", ha="center", va="center", fontsize=10)
    a.set_yticks(range(len(rows)), ["Base model"] + [f"Line Judge {s}" for s in seeds]); a.invert_yaxis()
    a.set_xlim(0, 28); a.set_xlabel("28 held-out real frames from 20 matches")
    a.set_title("Real frames: right call (blue), REVIEW (grey), wrong call (red)", loc="left", fontsize=11)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Line Judge makes the call where the base model only says REVIEW", x=0.01, ha="left", fontsize=13, weight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.savefig(HERE / "space" / "seeds.png")


if __name__ == "__main__":
    main()
