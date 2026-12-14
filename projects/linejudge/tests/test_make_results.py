"""Tests for saved evaluation report aggregation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from make_results import build_results, save_chart  # noqa: E402
from make_comparison import save_comparison  # noqa: E402
from generate_dataset import generate_dataset  # noqa: E402
from eval import evaluate  # noqa: E402


def _report(reward: float, seeds: list[int]) -> dict:
    splits = {}
    for split in ("eval", "shift_eval"):
        details = [
            {
                "seed": seed,
                "overall": {"count": 10, "mean_reward": reward + index * 0.1},
                "confusion": {
                    "IN": {"IN": 2, "OUT": 1, "REVIEW": 1, "INVALID": 0},
                    "OUT": {"IN": 1, "OUT": 2, "REVIEW": 1, "INVALID": 0},
                    "REVIEW": {"IN": 0, "OUT": 0, "REVIEW": 2, "INVALID": 0},
                },
            }
            for index, seed in enumerate(seeds)
        ]
        splits[split] = {"seed_reports": details, "last_seed_detail": details[-1]}
    return {"model": "public/example-model", "seeds": seeds, "splits": splits}


def test_build_results_three_seeds_and_chart(tmp_path: Path) -> None:
    result = build_results(_report(0.1, [42, 43, 44]), _report(0.7, [42, 43, 44]))
    assert result["combined_reward"] == {"base": 0.2, "fine_tuned": 0.8}
    assert result["splits"]["eval"]["base"]["reward"]["std"] == 0.1
    assert result["splits"]["eval"]["base"]["wrong_call_rate"]["mean"] == 0.2
    assert result["splits"]["shift_eval"]["fine_tuned"]["review_rate"]["mean"] == 0.4
    save_chart(result, tmp_path / "metrics.png")
    assert (tmp_path / "metrics.png").stat().st_size > 1000


def test_reject_missing_seed_details() -> None:
    report = _report(0.1, [42, 43, 44])
    del report["splits"]["eval"]["seed_reports"]
    with pytest.raises(ValueError, match="multi-seed"):
        build_results(report, _report(0.7, [42, 43, 44]))


def test_six_frame_comparison(tmp_path: Path) -> None:
    generate_dataset(out_dir=tmp_path, train_n=3, eval_n=6, shift_n=6, workers=1)
    base = evaluate(tmp_path, splits=["eval", "shift_eval"], backend="always-IN", seeds=[42])
    tuned = evaluate(tmp_path, splits=["eval", "shift_eval"], backend="oracle", seeds=[42])
    selected = save_comparison(base, tuned, tmp_path, tmp_path / "comparison.png")
    assert len(selected) == 5
    assert any(not item["base"]["ok"] and item["tuned"]["ok"] for item in selected)
    assert (tmp_path / "comparison.png").stat().st_size > 1000


def test_comparison_selects_four_wins_and_one_miss(tmp_path: Path) -> None:
    generate_dataset(out_dir=tmp_path, train_n=3, eval_n=9, shift_n=9, workers=1)
    base = evaluate(tmp_path, splits=["eval", "shift_eval"], backend="always-IN", seeds=[42])
    tuned = evaluate(tmp_path, splits=["eval", "shift_eval"], backend="oracle", seeds=[42])
    # Flip one shift_eval OUT frame in tuned to IN so there is a real honest miss
    shift_frames = tuned["splits"]["shift_eval"]["last_seed_detail"]["frame_outputs"]
    for frame in shift_frames:
        if '"call": "OUT"' in frame["answer"]:
            frame["answer"] = '{"call": "IN", "margin_cm": 1.0, "reason": "Called in on oblique view."}'
            break
    selected = save_comparison(base, tuned, tmp_path, tmp_path / "comparison_outcomes.png")
    assert len(selected) == 5
    assert sum(1 for item in selected if item["role"] == "win") == 4
    assert sum(1 for item in selected if item["role"] == "miss") == 1
    assert (tmp_path / "comparison_outcomes.png").stat().st_size > 1000
