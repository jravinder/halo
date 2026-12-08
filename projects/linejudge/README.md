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

## Contact sheet

![24 labeled synthetic frames](contact_sheet.png)
