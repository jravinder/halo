"""Tests for match-level real_train / real_holdout split, zero leakage, and 15/25/40% training mixes."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

LINEJUDGE_DIR = Path(__file__).resolve().parents[1]
if str(LINEJUDGE_DIR) not in sys.path:
    sys.path.insert(0, str(LINEJUDGE_DIR))

from prepare_mix import build_training_mix, match_key, split_real_by_match  # noqa: E402

DATA_REAL = LINEJUDGE_DIR / "data_real"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_real_holdout_frozen_and_zero_overlap() -> None:
    holdout_path = DATA_REAL / "real_holdout.jsonl"
    manifest_path = DATA_REAL / "real_holdout_sha256.json"
    grown_path = DATA_REAL / "real_train_grown.jsonl"

    assert holdout_path.exists(), "real_holdout.jsonl missing"
    assert manifest_path.exists(), "real_holdout_sha256.json missing"
    assert grown_path.exists(), "real_train_grown.jsonl missing"

    holdout_rows = _load_jsonl(holdout_path)
    grown_rows = _load_jsonl(grown_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Holdout is ~40% of the 66 real frames
    assert 22 <= len(holdout_rows) <= 32

    # Frozen SHA-256 list matches real_holdout.jsonl exactly
    actual_hashes = sorted(r["image_sha256"] for r in holdout_rows)
    assert actual_hashes == manifest["holdout_sha256"]

    # Zero match overlap and zero SHA-256 overlap between real_train (grown) and real_holdout
    holdout_matches = {match_key(r) for r in holdout_rows}
    train_matches = {match_key(r) for r in grown_rows}
    assert holdout_matches == set(manifest["holdout_matches"])
    assert holdout_matches.isdisjoint(train_matches), f"Match overlap: {holdout_matches & train_matches}"

    holdout_hashes = set(actual_hashes)
    train_hashes = {r["image_sha256"] for r in grown_rows}
    assert holdout_hashes.isdisjoint(train_hashes), f"Image hash overlap: {holdout_hashes & train_hashes}"

    # Holdout has OUT from both sports
    out_sports = {r["sport"] for r in holdout_rows if r["ground_truth"] == "OUT"}
    assert out_sports == {"tennis", "badminton"}

    # Holdout is never augmented
    for r in holdout_rows:
        assert r.get("origin", "base") == "base"
        assert "aug" not in r["id"]
        assert "nbr" not in r["id"]


def test_split_real_by_match_no_leakage() -> None:
    all_real = _load_jsonl(DATA_REAL / "real_eval.jsonl")
    tr, ho = split_real_by_match(all_real, holdout_frac=0.40, seed=42)
    assert len(tr) + len(ho) == len(all_real)
    assert {match_key(r) for r in tr}.isdisjoint({match_key(r) for r in ho})


@pytest.mark.parametrize("frac,expected_real", [(0.15, 529), (0.25, 1000), (0.40, 2000)])
def test_build_training_mix_fractions_and_no_holdout_leak(frac: float, expected_real: int) -> None:
    holdout_manifest = json.loads((DATA_REAL / "real_holdout_sha256.json").read_text(encoding="utf-8"))
    holdout_matches = set(holdout_manifest["holdout_matches"])
    holdout_hashes = set(holdout_manifest["holdout_sha256"])

    grown_rows = _load_jsonl(DATA_REAL / "real_train_grown.jsonl")
    synth_rows = [
        {"id": f"synth_{i}", "ground_truth": "IN", "images": [f"s_{i}.jpg"]}
        for i in range(3000)
    ]

    mix = build_training_mix(synth_rows, grown_rows, real_fraction=frac, seed=42)
    counts = Counter(r["domain"] for r in mix)
    assert counts["synthetic"] == 3000
    assert counts["real"] == expected_real
    assert abs(counts["real"] / len(mix) - frac) < 0.005

    for r in mix:
        if r["domain"] == "real":
            assert match_key(r) not in holdout_matches
            assert r["image_sha256"] not in holdout_hashes


def test_mix_configs_valid_yaml() -> None:
    for variant in ("mix15", "mix25", "mix40"):
        cfg_path = LINEJUDGE_DIR / "configs" / f"sft-muse-glimmer-30b-linejudge-lora-{variant}.yaml"
        assert cfg_path.exists(), f"Missing config: {cfg_path}"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert cfg["model_name_or_path"] == "meta-models/Muse-Glimmer-30B"
        assert cfg["use_peft"] is True
        assert variant in cfg["output_dir"]
