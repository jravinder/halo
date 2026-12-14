"""Evaluation harness for Line Judge.

Supports four backends:
  - oracle:    returns exact ground-truth JSON (upper bound, mean_reward = 1.0)
  - always-IN: always calls IN (naive baseline)
  - random:    uniformly random IN/OUT/REVIEW per seed
  - hf:        loads a HuggingFace VLM (base or + LoRA adapter) for real inference

Reports deterministic verifier metrics (mean reward, clear-frame accuracy,
escalation precision/recall/F1, margin MAE, per-sport and per-camera tables)
across eval and shift_eval splits, with multi-seed aggregation.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from generate_dataset import SYSTEM_PROMPT  # noqa: E402
from verifier import VALID_CALLS, score_predictions  # noqa: E402

DEFAULT_MODEL = "meta-models/Muse-Glimmer-30B"
DEFAULT_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def load_jsonl(path: Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


def run_oracle(records: list[dict[str, Any]]) -> list[str]:
    return [r["target_json"] for r in records]


def run_always_in(records: list[dict[str, Any]]) -> list[str]:
    payload = json.dumps(
        {"call": "IN", "margin_cm": 2.0, "reason": "Always-IN baseline calls every bounce inside."},
        ensure_ascii=True,
    )
    return [payload for _ in records]


def run_random(records: list[dict[str, Any]], seed: int) -> list[str]:
    rng = random.Random(seed)
    preds: list[str] = []
    for _ in records:
        call = rng.choice(VALID_CALLS)
        margin = round(rng.uniform(-6.0, 6.0), 2)
        preds.append(
            json.dumps(
                {"call": call, "margin_cm": margin, "reason": f"Random baseline selected {call}."},
                ensure_ascii=True,
            )
        )
    return preds


def _load_hf_model(model_id: str, revision: str | None, adapter: str | None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    template_path = _THIS_DIR.parents[1] / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
    debug_samples.append({"template_path": str(template_path), "exists": template_path.exists()})
    if template_path.exists() and "muse-glimmer" in model_id.lower():
        processor.chat_template = template_path.read_text(encoding="utf-8")

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return processor, model


debug_samples: list[dict[str, Any]] = []


def _final_message(raw: str) -> str:
    """Return the text of the final (to-user) message, dropping the to=self reasoning channel."""
    text = "<|start|>assistant" + raw
    finals = list(re.finditer(r"<\|start\|>assistant(?: to=user)?<\|message\|>", text))
    body = text[finals[-1].end():] if finals else text
    return re.sub(r"<\|[a-z_]+\|>", " ", body).strip()


def run_hf(
    records: list[dict[str, Any]],
    data_dir: Path,
    processor: Any,
    model: Any,
    *,
    seed: int,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
) -> list[str]:
    import torch
    from PIL import Image

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    preds: list[str] = []
    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    for rec in records:
        img_path = data_dir / rec["image_path"]
        img = Image.open(img_path).convert("RGB")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": rec["prompt"]},
                ],
            },
        ]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
        )
        inputs = processor(text=[prompt_text], images=[img], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        raw = processor.decode(out_ids[0][prompt_len:], skip_special_tokens=False)
        if len(debug_samples) < 2:
            debug_samples.append({"prompt": prompt_text[-1200:], "raw": raw[-3000:], "gen_tokens": int(out_ids.shape[1] - prompt_len)})
        preds.append(_final_message(raw))
    return preds


def _aggregate_seeds(seed_reports: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "mean_reward",
        "balanced_accuracy",
        "recall_IN",
        "recall_OUT",
        "recall_REVIEW",
        "valid_json_rate",
        "clear_accuracy",
        "escalation_precision",
        "escalation_recall",
        "escalation_f1",
        "margin_mae_cm",
    ]
    summary: dict[str, Any] = {"num_seeds": len(seed_reports)}
    for k in keys:
        vals = [r["overall"][k] for r in seed_reports if r["overall"].get(k) is not None]
        if not vals:
            summary[k] = {"mean": None, "std": None}
        else:
            summary[k] = {
                "mean": round(statistics.mean(vals), 4),
                "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            }
    return summary


def evaluate(
    data_dir: Path,
    *,
    splits: list[str],
    backend: str,
    seeds: list[int],
    model_id: str = DEFAULT_MODEL,
    revision: str | None = DEFAULT_REVISION,
    adapter: str | None = None,
    max_samples: int | None = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    hf_bundle = None
    if backend == "hf":
        hf_bundle = _load_hf_model(model_id, revision, adapter)

    report: dict[str, Any] = {
        "backend": backend,
        "model": model_id if backend == "hf" else backend,
        "adapter": adapter if backend == "hf" else None,
        "seeds": seeds,
        "splits": {},
    }

    for split in splits:
        jsonl_path = data_dir / f"{split}.jsonl"
        records = load_jsonl(jsonl_path, max_samples=max_samples)
        seed_reports: list[dict[str, Any]] = []

        for seed in seeds:
            if backend == "oracle":
                preds = run_oracle(records)
            elif backend == "always-IN":
                preds = run_always_in(records)
            elif backend == "random":
                preds = run_random(records, seed=seed)
            elif backend == "hf":
                assert hf_bundle is not None
                processor, model = hf_bundle
                preds = run_hf(
                    records,
                    data_dir,
                    processor,
                    model,
                    seed=seed,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                )
            else:
                raise ValueError(f"Unknown backend: {backend}")

            scored = score_predictions(records, preds)
            scored["seed"] = seed
            scored["debug"] = debug_samples
            scored["sample_outputs"] = [str(p)[:400] for p in preds[:8]]
            scored["frame_outputs"] = [
                {"id": rec["id"], "answer": pred} for rec, pred in zip(records, preds)
            ]
            seed_reports.append(scored)

        report["splits"][split] = {
            "summary": _aggregate_seeds(seed_reports),
            "last_seed_detail": seed_reports[-1],
            "seed_reports": seed_reports,
        }

    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Line Judge Eval | backend={report['backend']} | model={report['model']} | seeds={report['seeds']}",
    ]
    for split, data in report["splits"].items():
        s = data["summary"]
        detail = data["last_seed_detail"]
        lines.append(
            f"  [{split}] reward={s['mean_reward']['mean']:+.4f} (±{s['mean_reward']['std']:.4f}) | "
            f"bal_acc={s['balanced_accuracy']['mean']:.4f} "
            f"(R: IN={s['recall_IN']['mean']:.3f} OUT={s['recall_OUT']['mean']:.3f} REV={s['recall_REVIEW']['mean']:.3f}) | "
            f"clear_acc={s['clear_accuracy']['mean']:.3f} | "
            f"esc_P/R={s['escalation_precision']['mean']:.3f}/{s['escalation_recall']['mean']:.3f} | "
            f"margin_MAE={s['margin_mae_cm']['mean']} cm | valid_json={s['valid_json_rate']['mean']:.3f}"
        )
        sport_str = "  ".join(
            f"{sp}:{m['mean_reward']:+.3f}" for sp, m in detail["per_sport"].items()
        )
        cam_str = "  ".join(
            f"{cam}:{m['mean_reward']:+.3f}" for cam, m in detail["per_camera"].items()
        )
        lines.append(f"    per_sport:  {sport_str}")
        lines.append(f"    per_camera: {cam_str}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Line Judge models and baselines.")
    parser.add_argument("--data", type=Path, default=Path("projects/linejudge/data"), help="Dataset directory")
    parser.add_argument(
        "--split",
        choices=["eval", "shift_eval", "real_eval", "real_holdout", "real_holdout_v2", "both"],
        default="both",
        help="Dataset split(s) to evaluate",
    )
    parser.add_argument(
        "--backend",
        choices=["oracle", "always-IN", "random", "hf"],
        default="oracle",
        help="Evaluation backend",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HF model ID (for --backend hf)")
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION, help="HF model revision")
    parser.add_argument("--adapter", type=str, default=None, help="LoRA adapter path or HF repo ID")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated random seeds")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap per split")
    parser.add_argument(
        "--reasoning-effort", type=str, default="low", help="Muse Glimmer reasoning level (none|low|medium|high)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max new tokens for HF generation")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    splits = ["eval", "shift_eval"] if args.split == "both" else [args.split]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    report = evaluate(
        data_dir=args.data,
        splits=splits,
        backend=args.backend,
        seeds=seeds,
        model_id=args.model,
        revision=args.revision or None,
        adapter=args.adapter,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
    )
    print(format_report(report))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
