"""Pytest suite for Line Judge renderer, dataset generator, and deterministic verifier."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

LINEJUDGE_DIR = Path(__file__).resolve().parents[1]
if str(LINEJUDGE_DIR) not in sys.path:
    sys.path.insert(0, str(LINEJUDGE_DIR))

from generate_dataset import check_zero_overlap, generate_dataset  # noqa: E402
from render import (  # noqa: E402
    SHIFT_CAMERAS,
    SHIFT_PALETTES,
    SPORTS,
    TRAIN_CAMERAS,
    TRAIN_PALETTES,
    compute_geometry_metrics,
    render_scene,
    sample_scene_params,
)
from verifier import (  # noqa: E402
    REWARD_CONSERVATIVE_REVIEW,
    REWARD_CORRECT_CALL,
    REWARD_CORRECT_REVIEW,
    REWARD_INVALID_JSON,
    REWARD_WRONG_CALL,
    parse_prediction,
    score_predictions,
    score_single,
)


def test_parse_prediction_valid_and_fenced() -> None:
    raw = '{"call": "IN", "margin_cm": 2.35, "reason": "Ball overlaps the white line."}'
    p = parse_prediction(raw)
    assert p.valid is True
    assert p.call == "IN"
    assert p.margin_cm == pytest.approx(2.35)

    fenced = f"```json\n{raw}\n```"
    pf = parse_prediction(fenced)
    assert pf.valid is True
    assert pf.call == "IN"


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "IN",
        '{"call": "MAYBE", "margin_cm": 1.0, "reason": "Unsure."}',
        '{"call": "IN", "margin_cm": "2.0", "reason": "String margin."}',
        '{"call": "IN", "margin_cm": true, "reason": "Bool margin."}',
        '{"call": "IN", "margin_cm": 1.0, "reason": "   "}',
        '["IN", 1.0, "list"]',
    ],
)
def test_parse_prediction_rejects_invalid(bad_raw: str) -> None:
    parsed = parse_prediction(bad_raw)
    assert parsed.valid is False
    scored = score_single("IN", bad_raw, true_margin_cm=2.0)
    assert scored["reward"] == REWARD_INVALID_JSON


def test_reward_table_exact_values() -> None:
    ok_in = '{"call": "IN", "margin_cm": 3.0, "reason": "Clearly on the line."}'
    ok_out = '{"call": "OUT", "margin_cm": -3.0, "reason": "Clearly outside."}'
    ok_rev = '{"call": "REVIEW", "margin_cm": 0.1, "reason": "Too blurry to decide."}'

    assert score_single("IN", ok_in, 3.0)["reward"] == REWARD_CORRECT_CALL
    assert score_single("OUT", ok_out, -3.0)["reward"] == REWARD_CORRECT_CALL
    assert score_single("IN", ok_out, 3.0)["reward"] == REWARD_WRONG_CALL
    assert score_single("OUT", ok_in, -3.0)["reward"] == REWARD_WRONG_CALL
    assert score_single("REVIEW", ok_in, 0.1)["reward"] == REWARD_WRONG_CALL
    assert score_single("REVIEW", ok_out, -0.1)["reward"] == REWARD_WRONG_CALL
    assert score_single("REVIEW", ok_rev, 0.1)["reward"] == REWARD_CORRECT_REVIEW
    assert score_single("IN", ok_rev, 3.0)["reward"] == REWARD_CONSERVATIVE_REVIEW
    assert score_single("OUT", ok_rev, -3.0)["reward"] == REWARD_CONSERVATIVE_REVIEW


def test_geometry_and_threshold_consistency() -> None:
    for idx, sport in enumerate(SPORTS):
        for target_class in ("IN", "OUT", "REVIEW"):
            params = sample_scene_params(seed=5000 + idx * 10 + len(target_class), sport=sport, target_class=target_class)
            metrics = compute_geometry_metrics(params)
            assert metrics["ground_truth"] == target_class
            assert metrics["cm_per_px"] > 0.0
            assert metrics["threshold_cm"] >= params.threshold_k * metrics["cm_per_px"] - 1e-6
            if target_class == "REVIEW":
                assert abs(metrics["margin_cm"]) < metrics["threshold_cm"]
                assert metrics["is_clear"] is False
            elif target_class == "IN":
                assert metrics["margin_cm"] >= metrics["threshold_cm"]
                assert metrics["is_clear"] is True
            else:
                assert metrics["margin_cm"] <= -metrics["threshold_cm"]
                assert metrics["is_clear"] is True


def test_shift_eval_uses_unseen_palettes_and_cameras() -> None:
    train_palette_names = {p[0] for pals in TRAIN_PALETTES.values() for p in pals}
    shift_palette_names = {p[0] for pals in SHIFT_PALETTES.values() for p in pals}
    assert train_palette_names.isdisjoint(shift_palette_names)
    assert set(TRAIN_CAMERAS).isdisjoint(set(SHIFT_CAMERAS))

    params = sample_scene_params(seed=9999, shift=True)
    assert params.camera in SHIFT_CAMERAS
    assert params.palette_name in shift_palette_names


def test_render_scene_determinism() -> None:
    p = sample_scene_params(seed=42, sport="tennis", camera="oblique_corner", target_class="IN")
    b1, m1 = render_scene(p)
    b2, m2 = render_scene(p)
    assert b1 == b2
    assert m1["image_sha256"] == m2["image_sha256"]
    assert 448 <= m1["width"] <= 768
    assert 448 <= m1["height"] <= 768


def test_generate_dataset_zero_overlap_and_baselines(tmp_path: Path) -> None:
    manifest = generate_dataset(out_dir=tmp_path, train_n=33, eval_n=22, shift_n=22, workers=1)
    assert manifest["overlap"]["total_overlap"] == 0

    eval_records = [json.loads(line) for line in (tmp_path / "eval.jsonl").read_text().splitlines()]
    train_records = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    shift_records = [json.loads(line) for line in (tmp_path / "shift_eval.jsonl").read_text().splitlines()]
    assert check_zero_overlap({"train": train_records, "eval": eval_records, "shift_eval": shift_records})["total_overlap"] == 0

    # Oracle achieves exact max reward (+1.0) and quantized margin MAE <= 0.25 cm
    oracle_preds = [r["target_json"] for r in eval_records]
    oracle_res = score_predictions(eval_records, oracle_preds)
    assert oracle_res["overall"]["mean_reward"] == pytest.approx(1.0)
    assert oracle_res["overall"]["clear_accuracy"] == pytest.approx(1.0)
    assert oracle_res["overall"]["escalation_precision"] == pytest.approx(1.0)
    assert oracle_res["overall"]["escalation_recall"] == pytest.approx(1.0)
    assert oracle_res["overall"]["margin_mae_cm"] <= 0.25

    # Verify visible-only reasons (no cm/threshold numbers) and margin quantization
    for r in eval_records:
        target = json.loads(r["target_json"])
        assert "cm" not in target["reason"]
        assert "threshold" not in target["reason"].lower()
        m = target["margin_cm"]
        if r["ground_truth"] == "REVIEW":
            assert round(m * 10.0) == pytest.approx(m * 10.0)
        else:
            assert round(m * 2.0) == pytest.approx(m * 2.0)

    # Always-IN clearly lower than oracle
    always_in_preds = [json.dumps({"call": "IN", "margin_cm": 2.0, "reason": "Always IN baseline."}) for _ in eval_records]
    always_in_res = score_predictions(eval_records, always_in_preds)
    assert always_in_res["overall"]["mean_reward"] < 0.0
    assert always_in_res["overall"]["mean_reward"] < oracle_res["overall"]["mean_reward"] - 1.0

    # Random clearly lower than oracle
    rng = random.Random(7)
    random_preds = [
        json.dumps({"call": rng.choice(["IN", "OUT", "REVIEW"]), "margin_cm": rng.uniform(-5.0, 5.0), "reason": "Random."})
        for _ in eval_records
    ]
    random_res = score_predictions(eval_records, random_preds)
    assert random_res["overall"]["mean_reward"] < 0.2
    assert random_res["overall"]["mean_reward"] < oracle_res["overall"]["mean_reward"] - 0.8


def test_eval_backends_end_to_end(tmp_path: Path) -> None:
    from eval import evaluate

    generate_dataset(out_dir=tmp_path, train_n=11, eval_n=22, shift_n=22, workers=1)

    oracle_rep = evaluate(tmp_path, splits=["eval", "shift_eval"], backend="oracle", seeds=[42])
    always_in_rep = evaluate(tmp_path, splits=["eval", "shift_eval"], backend="always-IN", seeds=[42])
    random_rep = evaluate(tmp_path, splits=["eval", "shift_eval"], backend="random", seeds=[42, 43, 44])

    for split in ("eval", "shift_eval"):
        r_oracle = oracle_rep["splits"][split]["summary"]["mean_reward"]["mean"]
        r_in = always_in_rep["splits"][split]["summary"]["mean_reward"]["mean"]
        r_rand = random_rep["splits"][split]["summary"]["mean_reward"]["mean"]
        assert r_oracle == pytest.approx(1.0)
        assert r_in < 0.0
        assert r_rand < 0.2
        assert r_oracle > r_rand
        assert r_oracle > r_in

        bal_oracle = oracle_rep["splits"][split]["summary"]["balanced_accuracy"]["mean"]
        bal_in = always_in_rep["splits"][split]["summary"]["balanced_accuracy"]["mean"]
        assert bal_oracle == pytest.approx(1.0)
        assert bal_in == pytest.approx(1.0 / 3.0, abs=1e-3)
        assert always_in_rep["splits"][split]["summary"]["recall_IN"]["mean"] == pytest.approx(1.0)
        assert always_in_rep["splits"][split]["summary"]["recall_OUT"]["mean"] == pytest.approx(0.0)
        assert always_in_rep["splits"][split]["summary"]["recall_REVIEW"]["mean"] == pytest.approx(0.0)


def test_balanced_accuracy_and_per_class_recall_format() -> None:
    from eval import format_report

    records = [
        {"id": "0", "ground_truth": "IN", "margin_cm": 3.0, "sport": "tennis", "camera": "broadcast_real"},
        {"id": "1", "ground_truth": "IN", "margin_cm": 4.0, "sport": "tennis", "camera": "broadcast_real"},
        {"id": "2", "ground_truth": "OUT", "margin_cm": -3.0, "sport": "tennis", "camera": "broadcast_real"},
        {"id": "3", "ground_truth": "REVIEW", "margin_cm": 0.1, "sport": "tennis", "camera": "broadcast_real"},
    ]
    always_in = [json.dumps({"call": "IN", "margin_cm": 2.0, "reason": "Always IN."}) for _ in records]
    scored = score_predictions(records, always_in)
    assert scored["overall"]["balanced_accuracy"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert scored["overall"]["per_class_recall"] == {"IN": 1.0, "OUT": 0.0, "REVIEW": 0.0}

    # Check eval.py format_report prints bal_acc and per-class recall next to reward
    rep = {
        "backend": "always-IN",
        "model": "always-IN",
        "seeds": [42],
        "splits": {
            "eval": {
                "summary": {
                    "mean_reward": {"mean": -0.5, "std": 0.0},
                    "balanced_accuracy": {"mean": 0.3333, "std": 0.0},
                    "recall_IN": {"mean": 1.0, "std": 0.0},
                    "recall_OUT": {"mean": 0.0, "std": 0.0},
                    "recall_REVIEW": {"mean": 0.0, "std": 0.0},
                    "clear_accuracy": {"mean": 0.6667, "std": 0.0},
                    "escalation_precision": {"mean": 0.0, "std": 0.0},
                    "escalation_recall": {"mean": 0.0, "std": 0.0},
                    "margin_mae_cm": {"mean": 2.5, "std": 0.0},
                    "valid_json_rate": {"mean": 1.0, "std": 0.0},
                },
                "last_seed_detail": scored,
            }
        },
    }
    txt = format_report(rep)
    assert "bal_acc=0.3333" in txt
    assert "IN=1.000 OUT=0.000 REV=0.000" in txt
