# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`
- Team lead: `@jravinder`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Base vision-language models guess confidently on close sports line calls even when pixel resolution, oblique foreshortening, or motion blur makes the contact point unresolvable from a single frame. Line Judge builds a deterministic synthetic 3D court renderer (`projects/linejudge/render.py`), a zero-overlap 3,000/300/300 dataset (`projects/linejudge/generate_dataset.py`) spanning tennis, pickleball, and badminton, a strict JSON verifier with asymmetric error cost (`projects/linejudge/verifier.py`), and a Halo SFT LoRA recipe (`projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora.yaml`) that freezes the vision tower and adapts Muse Glimmer 30B's 52-layer language model to output calibrated `IN`, `OUT`, or `REVIEW` calls with signed margin estimates.

## Result

- Metric: deterministic verifier mean reward (`+1.0` correct clear call or correct `REVIEW`, `+0.2` conservative `REVIEW` on clear frame, `-2.0` wrong `IN`/`OUT` call, `-1.0` invalid JSON).
- Conditions: 1x `B200`, `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`), `eval` (300 frames) and `shift_eval` (300 frames, unseen court palettes and unseen low oblique camera), 3 seeds (`42,43,44`).
- Base `Muse-Glimmer-30B` (zero-shot): `TODO` (pending Modal GPU run).
- Fine-tuned `Muse-Glimmer-30B` LoRA: `TODO` (pending Modal GPU run).

## How to reproduce

```bash
# Generate synthetic dataset (CPU, under 3 minutes)
python3 projects/linejudge/generate_dataset.py --out projects/linejudge/data

# Evaluate base or LoRA-adapted Muse Glimmer 30B (1x B200, Halo container)
python3 projects/linejudge/eval.py --data projects/linejudge/data --split both --backend hf --model meta-models/Muse-Glimmer-30B --seeds 42,43,44
```

Requires 1x `B200` (180 GB) on `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; runtime `TODO` minutes.

## What it builds on

- `meta-models/Muse-Glimmer-30B` (Apache-2.0, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- White Circle Halo 1.3.0 SFT LoRA recipe (`examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml`)

## Limits

- Synthetic single-frame court bounces only; no real broadcast footage, multi-frame ball trajectories, or lens distortion.
- Does not handle full occlusion directly covering the ball-to-line contact point.
- GPU baseline and fine-tuned numbers are `TODO` until Modal credits are confirmed.

## Acknowledgment

- Rules read and accepted by: <!-- @jravinder, YYYY-MM-DD -->
