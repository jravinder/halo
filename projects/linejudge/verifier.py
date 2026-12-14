"""Deterministic verifier and reward scorer for Line Judge.

No LLM judge is used. Every prediction is parsed strictly as JSON:
    {"call": "IN|OUT|REVIEW", "margin_cm": <number>, "reason": "<one sentence>"}

Reward table:
    - Correct IN/OUT on a clear frame:       +1.0
    - Wrong IN/OUT (wrong side or on REVIEW): -2.0
    - REVIEW on a truly ambiguous frame:     +1.0
    - REVIEW on a clear frame:               +0.2
    - Invalid JSON / schema violation:       -1.0
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

VALID_CALLS = ("IN", "OUT", "REVIEW")

REWARD_CORRECT_CALL = 1.0
REWARD_WRONG_CALL = -2.0
REWARD_CORRECT_REVIEW = 1.0
REWARD_CONSERVATIVE_REVIEW = 0.2
REWARD_INVALID_JSON = -1.0

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedPrediction:
    valid: bool
    call: str | None = None
    margin_cm: float | None = None
    reason: str | None = None
    error: str | None = None


def parse_prediction(raw: str | dict[str, Any]) -> ParsedPrediction:
    """Parse a raw model string (or dict) into a validated ParsedPrediction."""
    if isinstance(raw, dict):
        obj = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ParsedPrediction(valid=False, error="empty_output")
        match = _FENCE_RE.search(text)
        if match:
            text = match.group(1).strip()
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return ParsedPrediction(valid=False, error=f"json_decode_error: {exc.msg}")
    else:
        return ParsedPrediction(valid=False, error="unsupported_type")

    if not isinstance(obj, dict):
        return ParsedPrediction(valid=False, error="not_a_json_object")

    call = obj.get("call")
    if not isinstance(call, str) or call.strip().upper() not in VALID_CALLS:
        return ParsedPrediction(valid=False, error="invalid_call")
    call_norm = call.strip().upper()

    margin = obj.get("margin_cm")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        return ParsedPrediction(valid=False, error="invalid_margin_cm")
    margin_f = float(margin)
    if not math.isfinite(margin_f):
        return ParsedPrediction(valid=False, error="non_finite_margin_cm")

    reason = obj.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return ParsedPrediction(valid=False, error="invalid_reason")

    return ParsedPrediction(
        valid=True,
        call=call_norm,
        margin_cm=margin_f,
        reason=reason.strip(),
    )


def score_single(ground_truth: str, raw_prediction: str | dict[str, Any], true_margin_cm: float | None = None) -> dict[str, Any]:
    """Score one prediction against ground truth."""
    gt = ground_truth.strip().upper()
    if gt not in VALID_CALLS:
        raise ValueError(f"Invalid ground_truth: {ground_truth}")

    parsed = parse_prediction(raw_prediction)
    if not parsed.valid:
        return {
            "valid": False,
            "error": parsed.error,
            "ground_truth": gt,
            "pred_call": None,
            "pred_margin_cm": None,
            "reward": REWARD_INVALID_JSON,
            "margin_abs_error_cm": None,
        }

    pred = parsed.call
    if pred == "REVIEW":
        reward = REWARD_CORRECT_REVIEW if gt == "REVIEW" else REWARD_CONSERVATIVE_REVIEW
    else:
        reward = REWARD_CORRECT_CALL if pred == gt else REWARD_WRONG_CALL

    margin_err = None
    if true_margin_cm is not None and parsed.margin_cm is not None:
        margin_err = abs(parsed.margin_cm - float(true_margin_cm))

    return {
        "valid": True,
        "error": None,
        "ground_truth": gt,
        "pred_call": pred,
        "pred_margin_cm": parsed.margin_cm,
        "reward": reward,
        "margin_abs_error_cm": margin_err,
    }


def _aggregate_group(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "count": 0,
            "valid_json_rate": 0.0,
            "mean_reward": 0.0,
            "balanced_accuracy": 0.0,
            "recall_IN": 0.0,
            "recall_OUT": 0.0,
            "recall_REVIEW": 0.0,
            "per_class_recall": {c: 0.0 for c in VALID_CALLS},
            "clear_count": 0,
            "clear_accuracy": 0.0,
            "clear_wrong_rate": 0.0,
            "clear_review_rate": 0.0,
            "review_count": 0,
            "escalation_precision": 0.0,
            "escalation_recall": 0.0,
            "escalation_f1": 0.0,
            "margin_mae_cm": None,
        }

    valid_n = sum(1 for x in items if x["valid"])
    mean_reward = sum(x["reward"] for x in items) / n

    clear_items = [x for x in items if x["ground_truth"] in ("IN", "OUT")]
    clear_n = len(clear_items)
    clear_correct = sum(1 for x in clear_items if x["pred_call"] == x["ground_truth"])
    clear_review = sum(1 for x in clear_items if x["pred_call"] == "REVIEW")
    clear_wrong = sum(
        1 for x in clear_items if x["valid"] and x["pred_call"] in ("IN", "OUT") and x["pred_call"] != x["ground_truth"]
    )

    review_gt = sum(1 for x in items if x["ground_truth"] == "REVIEW")
    review_pred = sum(1 for x in items if x["pred_call"] == "REVIEW")
    review_tp = sum(1 for x in items if x["ground_truth"] == "REVIEW" and x["pred_call"] == "REVIEW")

    esc_prec = (review_tp / review_pred) if review_pred > 0 else 0.0
    esc_rec = (review_tp / review_gt) if review_gt > 0 else 0.0
    esc_f1 = (2.0 * esc_prec * esc_rec / (esc_prec + esc_rec)) if (esc_prec + esc_rec) > 0 else 0.0

    margin_errs = [x["margin_abs_error_cm"] for x in items if x["margin_abs_error_cm"] is not None]
    margin_mae = (sum(margin_errs) / len(margin_errs)) if margin_errs else None

    recalls: dict[str, float] = {}
    for cls in VALID_CALLS:
        gt_cls = sum(1 for x in items if x["ground_truth"] == cls)
        tp_cls = sum(1 for x in items if x["ground_truth"] == cls and x["pred_call"] == cls)
        recalls[cls] = (tp_cls / gt_cls) if gt_cls > 0 else 0.0
    balanced_accuracy = sum(recalls[c] for c in VALID_CALLS) / float(len(VALID_CALLS))

    return {
        "count": n,
        "valid_json_rate": round(valid_n / n, 4),
        "mean_reward": round(mean_reward, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "recall_IN": round(recalls["IN"], 4),
        "recall_OUT": round(recalls["OUT"], 4),
        "recall_REVIEW": round(recalls["REVIEW"], 4),
        "per_class_recall": {c: round(recalls[c], 4) for c in VALID_CALLS},
        "clear_count": clear_n,
        "clear_accuracy": round(clear_correct / clear_n, 4) if clear_n > 0 else 0.0,
        "clear_wrong_rate": round(clear_wrong / clear_n, 4) if clear_n > 0 else 0.0,
        "clear_review_rate": round(clear_review / clear_n, 4) if clear_n > 0 else 0.0,
        "review_count": review_gt,
        "escalation_precision": round(esc_prec, 4),
        "escalation_recall": round(esc_rec, 4),
        "escalation_f1": round(esc_f1, 4),
        "margin_mae_cm": round(margin_mae, 4) if margin_mae is not None else None,
    }


def score_predictions(
    records: list[dict[str, Any]],
    predictions: list[str | dict[str, Any]],
) -> dict[str, Any]:
    """Score a batch of predictions against dataset records with per-sport and per-camera breakdowns."""
    if len(records) != len(predictions):
        raise ValueError(f"Length mismatch: {len(records)} records vs {len(predictions)} predictions")

    scored_items: list[dict[str, Any]] = []
    by_sport: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    confusion: dict[str, dict[str, int]] = {
        gt: {"IN": 0, "OUT": 0, "REVIEW": 0, "INVALID": 0} for gt in VALID_CALLS
    }

    for rec, pred in zip(records, predictions):
        res = score_single(
            ground_truth=rec["ground_truth"],
            raw_prediction=pred,
            true_margin_cm=rec.get("margin_cm"),
        )
        res["id"] = rec.get("id")
        res["sport"] = rec.get("sport", "unknown")
        res["camera"] = rec.get("camera", "unknown")
        scored_items.append(res)
        by_sport[res["sport"]].append(res)
        by_camera[res["camera"]].append(res)
        pred_bucket = res["pred_call"] if res["valid"] and res["pred_call"] is not None else "INVALID"
        confusion[res["ground_truth"]][pred_bucket] += 1

    return {
        "overall": _aggregate_group(scored_items),
        "per_sport": {k: _aggregate_group(v) for k, v in sorted(by_sport.items())},
        "per_camera": {k: _aggregate_group(v) for k, v in sorted(by_camera.items())},
        "confusion": confusion,
    }
