"""Timed rerun check: base model vs published Line Judge adapter on a fixed frame subset.

Fits the 30-minute judge rerun. Loads Muse Glimmer 30B once, scores the first N frames of the
deterministic `eval` and `shift_eval` splits with the base model, then attaches the LoRA adapter
to the same weights and scores the same frames again. Seed 42, greedy decoding, 1,024 new tokens,
reasoning level low: the settings of the full evaluation.

It reproduces the subset rewards of two recorded runs, re-scored on the same frames:
  base     results/modal/baseline_frames.json   (base model, seed-42 inference)
  adapter  results/modal/sft_lora_mix25_both.json (25% real-mix adapter, training seed 42)
and reports, per split, how many frame calls match the recorded run. The full 600-frame numbers
in competition/submission.yaml come from finetune.eval_command, not from this check.

    python3 projects/linejudge/scripts/rerun_check.py --adapter <hf_owner/repo> --out-dir /tmp/lj
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from verifier import parse_prediction, score_predictions  # noqa: E402

SPLITS = ("eval", "shift_eval")
REFERENCES = {
    "base": PROJECT / "results" / "modal" / "baseline_frames.json",
    "adapter": PROJECT / "results" / "modal" / "sft_lora_mix25_both.json",
}


def _call(answer: str) -> str:
    parsed = parse_prediction(answer)
    return parsed.call if parsed.valid else "INVALID"


def _reference(path: Path, split: str, records: list[dict]) -> tuple[float, list[str]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    answers = {x["id"]: x["answer"] for x in report["splits"][split]["last_seed_detail"]["frame_outputs"]}
    preds = [answers[r["id"]] for r in records]
    return score_predictions(records, preds)["overall"]["mean_reward"], [_call(p) for p in preds]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", required=True, help="Published LoRA adapter (HF repo ID or path)")
    parser.add_argument("--n", type=int, default=5, help="Frames per split (first N; at most 40)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Work dir outside the repository")
    args = parser.parse_args()
    if not 1 <= args.n <= 40:
        parser.error("--n must be 1 to 40: the recorded base run covers the first 40 frames per split")
    if args.adapter == "ADAPTER_REPO":
        parser.error("replace the ADAPTER_REPO placeholder with the published adapter ID")

    data_dir = args.out_dir / "data"
    subprocess.run(
        [sys.executable, str(PROJECT / "generate_dataset.py"), "--out", str(data_dir),
         "--train-n", "0", "--eval-n", str(args.n), "--shift-n", str(args.n), "--workers", "8"],
        check=True,
    )

    import eval as lj_eval

    records = {
        sp: lj_eval.load_jsonl(data_dir / f"{sp}.jsonl") for sp in SPLITS
    }
    t0 = time.time()
    processor, model = lj_eval._load_hf_model(lj_eval.DEFAULT_MODEL, lj_eval.DEFAULT_REVISION, adapter=None)
    timings = {"base_load_s": round(time.time() - t0, 1)}
    print(f"base model load {timings['base_load_s']} s", flush=True)

    results: dict[str, dict] = {}
    for side in ("base", "adapter"):
        if side == "adapter":
            from peft import PeftModel

            t0 = time.time()
            model = PeftModel.from_pretrained(model, args.adapter)
            model.eval()
            timings["adapter_load_s"] = round(time.time() - t0, 1)
        results[side] = {}
        for sp in SPLITS:
            t0 = time.time()
            preds = lj_eval.run_hf(records[sp], data_dir, processor, model, seed=42, max_new_tokens=1024)
            timings[f"{side}_{sp}_s"] = round(time.time() - t0, 1)
            reward = score_predictions(records[sp], preds)["overall"]["mean_reward"]
            ref_reward, ref_calls = _reference(REFERENCES[side], sp, records[sp])
            matches = sum(_call(p) == c for p, c in zip(preds, ref_calls))
            results[side][sp] = {
                "frames": len(preds),
                "reward": reward,
                "reference_reward": ref_reward,
                "calls_matching_reference": matches,
                "answers": [{"id": r["id"], "answer": p} for r, p in zip(records[sp], preds)],
            }
            print(f"{side:8s} {sp:10s} n={len(preds)} reward={reward:+.4f} "
                  f"reference={ref_reward:+.4f} calls_match={matches}/{len(preds)} "
                  f"time={timings[f'{side}_{sp}_s']} s", flush=True)

    out_path = args.out_dir / "rerun_check.json"
    out_path.write_text(json.dumps({"adapter": args.adapter, "n": args.n, "timings_s": timings, "results": results}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
