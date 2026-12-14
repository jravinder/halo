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

A single camera frame settles most line calls, but some frames cannot: motion blur, a low camera or a coarse pixel scale hide whether the ball touched the line. Base vision-language models guess on those frames. Line Judge adds a deterministic 3D court renderer (`projects/linejudge/render.py`), a 3,000/300/300 synthetic dataset with no overlap between splits across tennis, pickleball and badminton (`projects/linejudge/generate_dataset.py`), a strict JSON verifier that costs a wrong call twice a correct one (`projects/linejudge/verifier.py`), and a Halo SFT LoRA recipe. The tuned Muse Glimmer 30B answers `IN`, `OUT` or `REVIEW` with a signed margin in cm, and says `REVIEW` when the frame cannot resolve the contact.

An adapter trained on synthetic frames alone did not carry to real broadcast frames. The final adapter uses a 25% real mix (`projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora-mix25.yaml`): 4,000 training rows, 3,000 synthetic and 1,000 real. The real rows (570 tennis, 430 badminton) are built from 507 distinct images in 34 matches (20 tennis, 14 badminton) of the public RacketVision dataset, including near-bounce neighbor frames and light crop augmentation. The published dataset holds these exact 1,000 rows as labels and pointers. Real labels come from court geometry (`projects/linejudge/real_labels.py`, `projects/linejudge/prepare_mix.py`), not from human line calls. 28 real frames (16 tennis, 12 badminton) from 20 other matches are held out; no match is in both sets. RacketVision images are not published.

## Result

- Metric: verifier mean reward. `+1` correct call or `REVIEW` on an ambiguous frame, `+0.2` `REVIEW` on a clear frame, `-2` wrong `IN`/`OUT`, `-1` invalid answer. An oracle that reads the true geometry scores `+1.0`.
- Conditions: 1x `B200`, `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`), `eval` (300 frames) and `shift_eval` (300 frames, unseen palettes and an unseen low camera), adapters trained with seeds 42, 43 and 44, greedy decoding, reasoning level low, at most 1,024 new tokens. The seed 42 adapter is the published one.
- Both splits (600 synthetic frames), mean of 3 seeds: base `+0.0974`, Line Judge `+0.8889`.
- `eval`: base `+0.004`, Line Judge `+0.9262` (seeds `+0.954` / `+0.904` / `+0.921`). Clear-frame accuracy 0.7022 to 0.9659. `REVIEW` recall on ambiguous frames 0.36 to 0.9289.
- `shift_eval`: base `+0.1907`, Line Judge `+0.8515` (seeds `+0.884` / `+0.807` / `+0.863`).
- Held-out real frames (28): balanced accuracy 0.36 to 0.62 (seeds 0.70 / 0.66 / 0.50). Reward base `+0.400`, Line Judge `+0.564` / `+0.371` / `+0.050`. The base model answers `REVIEW` on 27 of 28 frames; Line Judge makes calls but gets 3 to 7 of them wrong, so real-frame reward depends on the seed.
- Larger held-out real set (131 frames, 41 bounces, 31 matches; no match or image shared with training; 95% ranges resample whole bounces): balanced accuracy base 0.32 [0.28, 0.37], Line Judge 0.69 [0.57, 0.81] / 0.65 [0.53, 0.77] / 0.62 [0.50, 0.73]. Counted on the 98 clear frames: base calls 4 right (REVIEW on 122 of all 131 frames); seeds 75 / 59 / 61 right with 9 / 7 / 12 wrong. Wrong IN/OUT on clear frames 2% to 7-12%. Reward base 0.32, seeds 0.41 / 0.42 / 0.23 (ranges overlap; no reward gain claimed). Files: `projects/linejudge/data_real/real_holdout_v2.jsonl`, `projects/linejudge/results/modal/real_holdout_v2_metrics_ci.json`.
- Small-model baseline (MobileNetV3-small, 1.5M parameters, same 4,000 rows, 3 seeds): synthetic eval +0.975 (0.2% wrong), shift_eval +0.309 (20% wrong), real 28 frames balanced accuracy 0.39. It wins in distribution and fails under shift; `projects/linejudge/baseline_small/`.

## How to reproduce

On one B200 in the Halo Blackwell 1.3.0 image, `run.command` checks the base model on the first six deterministic frames from each held-out split. Only this command is subject to the 30-minute rerun budget. The estimate is six minutes per pass with cached weights.

For scoring, `finetune.eval_command` regenerates all 300 `eval` and 300 `shift_eval` frames and evaluates the adapter with seed 42 and a 1,024-new-token cap. Set `LINEJUDGE_ADAPTER_REPO` to the published Hugging Face adapter ID. To score the base model on the same frames, use the same command with the adapter check and flag removed.

Build the synthetic data and the real mixes on Modal with `modal run projects/linejudge/modal_train.py --stage prepare` (downloads RacketVision and rebuilds the real labels). Then train with `--stage train --variant mix25 --seed 42` (and 43, 44) on the same volume.

## What it builds on

- `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Halo's Muse Glimmer SFT LoRA example (`examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml`)
- Hugging Face PEFT's LoRA implementation
- RacketVision (Dong et al., AAAI 2026, arXiv:2511.17045, https://huggingface.co/datasets/linfeng302/RacketVision, MIT on the dataset card). Used for real training rows and the real held-out set. Its frames are broadcast footage whose rights are not verified, so no frame images are published; the published dataset holds labels and pointers only.

## Limits

- Real held-out set is 28 frames with geometry-derived labels, not official line calls. Real-frame reward varies by seed and is below the synthetic result.
- Badminton frames fail a strict landing check (0 of 52 in the 131-frame set; the shuttle is often still in flight), so real-frame landing claims are tennis only. All tennis OUT frames in that set come from one bounce.
- Pickleball is synthetic only.
- Single frame: no multi-frame ball tracks, no lens distortion, and no handling of contact hidden by a player.

## Acknowledgment

- Rules read and accepted by: @jravinder, 2026-12-08 (solo entry)
