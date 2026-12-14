# Line Judge

Calibrated single-frame line-call post-training for `meta-models/Muse-Glimmer-30B` on Halo (`ft-meta` track).

## Idea

A single broadcast or courtside frame can decide most line calls, but not all of them. Base vision-language models guess confidently even when motion blur, oblique foreshortening, or pixel scale makes the contact edge unresolvable. Line Judge teaches `Muse-Glimmer-30B` to call `IN` or `OUT` when the frame supports a call, and to answer `REVIEW` when the bounce falls inside the frame's physical resolution limit.

## Geometry and labels

All frames are synthetic, rendered from known 3D court geometry across three sports: `tennis`, `pickleball`, and `badminton` (public rule: a ball or shuttlecock touching any part of the boundary line is `IN`).

- **World coordinates:** The main boundary line occupies `x in [-line_width_cm, 0]`. `x <= 0` is in-bounds and `x > 0` is out-of-bounds. A perpendicular interior court line extends only into `x <= 0` so the in-bounds side stays geometrically clear even under unseen court colors.
- **Signed margin:** `margin_cm = contact_radius_cm - contact_x_cm`. Positive values mean the contact patch touches or crosses inside the line (`IN`); negative values mean a gap outside the outer edge (`OUT`).
- **Resolvable threshold:** `threshold_cm = k * cm_per_px + blur_width_cm` (`k = 2.5`), where `cm_per_px` is computed analytically at the contact point along the line normal and `blur_width_cm` is the projected motion blur width.
  - `|margin_cm| < threshold_cm` -> `REVIEW`
  - `margin_cm >= threshold_cm` -> `IN`
  - `margin_cm <= -threshold_cm` -> `OUT`

## Splits

| Split | Frames | Cameras | Court palettes |
|---|---:|---|---|
| `train` | 3,000 | `top_down`, `oblique_baseline`, `oblique_sideline`, `oblique_corner` | Seen palettes (10 total across 3 sports) |
| `eval` | 300 | Same 4 cameras (disjoint seeds) | Seen palettes |
| `shift_eval` | 300 | Unseen `oblique_low_wide` (15-22 deg elevation) | Unseen palettes (9 total across 3 sports) |

`generate_dataset.py` enforces zero cross-split overlap on both image SHA-256 hash and canonical parameter tuple.

## Deterministic verifier

The model responds with strict JSON:

```json
{"call": "IN|OUT|REVIEW", "margin_cm": 2.4, "reason": "<one sentence>"}
```

Reward table (`verifier.py`, no LLM judge):

- Correct `IN` or `OUT` on a clear frame: `+1.0`
- Wrong `IN` or `OUT` (wrong side, or guessing on a `REVIEW` frame): `-2.0`
- `REVIEW` on a truly ambiguous frame: `+1.0`
- `REVIEW` on a clear frame: `+0.2`
- Invalid JSON or schema violation: `-1.0`

## Quick start (CPU)

```bash
# 1. Generate train (3000), eval (300), and shift_eval (300) splits
python projects/linejudge/generate_dataset.py --out projects/linejudge/data

# 2. Run unit tests (renderer, zero-overlap, verifier, eval backends)
pytest projects/linejudge/tests

# 3. Run baseline evaluations
python projects/linejudge/eval.py --data projects/linejudge/data --backend oracle --seeds 42
python projects/linejudge/eval.py --data projects/linejudge/data --backend always-IN --seeds 42
python projects/linejudge/eval.py --data projects/linejudge/data --backend random --seeds 42,43,44

# 4. Regenerate the 24-frame contact sheet
python projects/linejudge/generate_dataset.py --contact-sheet projects/linejudge/contact_sheet.png --only-contact-sheet
```

## Training and evaluation on GPU

- **Halo SFT LoRA config:** `projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora.yaml` (freezes vision tower and projector; adapts the 52-layer language model's 7 projections).
- **Modal runner:** `projects/linejudge/modal_train.py` (1x `B200` on `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).
- **HF model evaluation:**

```bash
python projects/linejudge/eval.py \
  --data projects/linejudge/data \
  --backend hf \
  --model meta-models/Muse-Glimmer-30B \
  --adapter <adapter_path_or_hub_id> \
  --seeds 42,43,44
```

## Reproduce

Three commands, from short to long. Replace `ADAPTER_REPO` with the published adapter ID.

**1. Timed rerun check (`run.command`, 167 s measured on one B200).** Loads the base model once, scores the first 5 frames of `eval` and of `shift_eval`, attaches the adapter to the same weights, and scores the same 10 frames again. Seed 42, greedy decoding, 1,024 new tokens. Outputs go to a temp dir outside the repo. On Halo's `base_commit`, which has no `projects/linejudge`, the command prints that and exits 0; on this commit any failure stops it with an error.

```bash
out="$(mktemp -d)"; python3 projects/linejudge/scripts/rerun_check.py --adapter ADAPTER_REPO --n 5 --out-dir "$out"
```

It prints each reward next to the reward of the recorded run on the same frames, how many frame calls match that run, and the time of each step:

| Side | Recorded run | eval (5) | shift_eval (5) |
|---|---|---|---|
| Base | `results/modal/baseline_frames.json` | -0.20 | -0.36 |
| Adapter (25% real mix, training seed 42) | `results/modal/sft_lora_mix25_both.json` | +1.00 | +0.40 |

These are subset numbers, not the manifest's 600-frame result. The generator is prefix-stable (frame `i` depends only on its index), so the first 5 frames are the frames the recorded runs scored. Re-scoring the recorded base answers on the first 40 frames gives -0.145 / +0.245, the stored values.

Measured on Dec 12, on one Modal B200 with the Halo Blackwell 1.3.0 image and the weights cached on the volume (no download), with the seed-42 mix25 checkpoint as the adapter:

- `--n 5`: 167 s for the whole command. Base load 24 s; base 74 s (`eval`) + 40 s (`shift_eval`), 11.4 s per frame; adapter 11 s + 11 s, 2.2 s per frame. All 20 calls matched the recorded runs. Four runs take 11 min.
- `--n 10`: 502 s, all 40 calls matched. Four runs would take 34 min, over the 30-minute budget, so the command uses `--n 5`.

The base model is the slow side: it writes long reasoning before its answer. The first download of the 30B weights is not in these numbers.

**2. Full held-out evaluation (`finetune.eval_command`).** Scores all 300 `eval` and 300 `shift_eval` frames: about 46 min for an adapter, and 79 min (`eval`) and 36 min (`shift_eval`) for the base model. This gives `extra.eval_value` and `extra.shift_eval_value` for one training seed. The `real_holdout` split (28 frames) needs the RacketVision images, which are not in the repository (`data_real/SOURCES.md`).

**3. Training (`finetune.command`).** `configs/sft-muse-glimmer-30b-linejudge-lora-mix25.yaml` with `--seed=42`, then 43 and 44 for the 3-seed mean. Its dataset path is on the Modal volume: build the data with `generate_dataset.py` and `prepare_mix.py` first.

## Contact sheet

![24 labeled synthetic frames](contact_sheet.png)
