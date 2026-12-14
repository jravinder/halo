"""Build baseline_small/results.json + README.md from raw_<tag>.json, results/seeds.json and results/modal."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPLITS = ("eval", "shift_eval", "real_holdout")
L4_USD_PER_HR = 0.80  # Modal list price for L4 (approx; check modal.com/pricing)
LORA_FILES = {
    "base": {"eval": "baseline_eval.json", "shift_eval": "baseline_shift_eval.json", "real_holdout": "baseline_real_holdout.json"},
    "42": {"eval": "sft_lora_mix25_both.json", "shift_eval": "sft_lora_mix25_both.json", "real_holdout": "sft_lora_mix25_real_holdout.json"},
    "43": {"eval": "mix25_s43_both_lora.json", "shift_eval": "mix25_s43_both_lora.json", "real_holdout": "mix25_s43_real_holdout_lora.json"},
    "44": {"eval": "mix25_s44_both_lora.json", "shift_eval": "mix25_s44_both_lora.json", "real_holdout": "mix25_s44_real_holdout_lora.json"},
}


def row(overall: dict, confusion: dict) -> dict:
    # Everything but reward is derived from the confusion matrix so old and new reports compare the same way.
    c = confusion
    n = sum(sum(r.values()) for r in c.values())
    rec = {t: c[t][t] / sum(c[t].values()) for t in c}
    clear = sum(sum(c[t].values()) for t in ("IN", "OUT"))
    wrong = sum(c[t][k] for t in c for k in ("IN", "OUT") if k != t)
    return {
        "reward": overall["mean_reward"],
        "wrong_in_out_rate": round(wrong / n, 4),  # wrong IN/OUT calls (incl. on REVIEW frames) / all frames
        "clear_accuracy": round((c["IN"]["IN"] + c["OUT"]["OUT"]) / clear, 4),
        "review_recall": round(rec["REVIEW"], 4),
        "balanced_accuracy": round(sum(rec.values()) / 3, 4),
        "confusion": c,
    }


def sport_row(m: dict) -> dict:
    return {"reward": m["mean_reward"], "balanced_accuracy": m["balanced_accuracy"], "clear_accuracy": m["clear_accuracy"],
            "review_recall": m.get("recall_REVIEW", m.get("per_class_recall", {}).get("REVIEW"))}


def lora_reports() -> dict:
    out = {}
    for who, files in LORA_FILES.items():
        out[who] = {}
        for sp, f in files.items():
            d = json.loads((ROOT / "results" / "modal" / f).read_text())["splits"][sp]["last_seed_detail"]
            out[who][sp] = row(d["overall"], d["confusion"])
            if sp == "real_holdout":
                for sport, m in d["per_sport"].items():
                    out[who][f"real_holdout_{sport}"] = sport_row(m)
    return out


def mean_std(vals):
    return {"mean": round(st.mean(vals), 4), "std": round(st.stdev(vals), 4) if len(vals) > 1 else 0.0, "per_seed": vals}


def aggregate(per_seed: dict, keys) -> dict:
    agg = {}
    for sp in per_seed[next(iter(per_seed))]:
        agg[sp] = {k: mean_std([per_seed[s][sp][k] for s in per_seed]) for k in keys if per_seed[next(iter(per_seed))][sp].get(k) is not None}
    return agg


def main(tag: str = "run1") -> None:
    raw = json.loads((HERE / f"raw_{tag}.json").read_text())
    small = {}
    runs = []
    for r in raw["reports"]:
        s = str(r["seed"])
        small[s] = {}
        for sp in SPLITS:
            small[s][sp] = row(r["splits"][sp]["overall"], r["splits"][sp]["confusion"])
        for sport, m in r["splits"]["real_holdout"]["per_sport"].items():
            small[s][f"real_holdout_{sport}"] = sport_row(m)
        runs.append({k: r[k] for k in ("seed", "gpu", "modal_gpu", "input_px", "params", "train_rows", "val_rows",
                                       "best_epoch", "epochs_run", "best_val_reward", "ms_per_frame_batch1", "train_sec", "wall_sec")})
    keys = ("reward", "wrong_in_out_rate", "clear_accuracy", "review_recall", "balanced_accuracy")
    lora = lora_reports()
    lora_seeds = {k: v for k, v in lora.items() if k != "base"}
    gpu_sec = sum(r["wall_sec"] for r in runs)
    out = {
        "model": "torchvision mobilenet_v3_small, ImageNet1K_V1 init, 3-class head",
        "train_data": "/mnt/halo/datasets/linejudge_raw/train_mix25.jsonl on Modal volume halo-linejudge-runs (exact LoRA rows, 3000 synth + 1000 real); 10% held out by image for early stopping",
        "metric_code": "verifier.score_predictions (same as eval.py); margin_cm is a 0.0 placeholder so margin MAE is not meaningful",
        "runs": runs,
        "modal": {"gpu": runs[0]["modal_gpu"], "parallel_seeds": len(runs), "gpu_seconds_total": round(gpu_sec, 1),
                  "client_wall_sec": raw["client_wall_sec"],
                  "est_cost_usd": round(gpu_sec / 3600 * L4_USD_PER_HR, 2), "price_assumption_usd_per_gpu_hr": L4_USD_PER_HR},
        "small_mean": aggregate(small, keys),
        "lora_mean": aggregate(lora_seeds, keys),
        "base": lora["base"],
        "small_per_seed": small,
        "lora_per_seed": lora_seeds,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")

    def cell(d, sp):
        return f"{d[sp]['reward']:+.3f} / {d[sp]['balanced_accuracy']:.3f}"

    def cellm(d, sp):
        return f"{d[sp]['reward']['mean']:+.3f} / {d[sp]['balanced_accuracy']['mean']:.3f}"

    cols = ("eval", "shift_eval", "real_holdout", "real_holdout_tennis", "real_holdout_badminton")
    ms = st.mean(r["ms_per_frame_batch1"]["fp32"] for r in runs)
    lines = [
        f"# Small-model baseline: MobileNetV3-small ({runs[0]['params']/1e6:.2f}M params, {runs[0]['input_px']}px) vs Muse-Glimmer-30B LoRA, same train_mix25 rows, same verifier. Cells: reward / balanced acc, 3-seed means.",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
        "| base 30B (1 run) | " + " | ".join(cell(lora["base"], c) for c in cols) + " |",
        "| LoRA 30B, seeds 42-44 | " + " | ".join(cellm(out["lora_mean"], c) for c in cols) + " |",
        f"| small, seeds 42-44 | " + " | ".join(cellm(out["small_mean"], c) for c in cols) + f" |\n\nSmall model: {ms:.1f} ms/frame (batch 1, fp32, {runs[0]['gpu']}); Modal {len(runs)}x {runs[0]['modal_gpu']} in parallel, {gpu_sec/60:.0f} GPU-min total (~${out['modal']['est_cost_usd']}). real_holdout is 28 frames (16 tennis, 12 badminton): treat it as noisy. Full metrics in results.json; rerun with modal_small.py then summarize.py.",
    ]
    (HERE / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
