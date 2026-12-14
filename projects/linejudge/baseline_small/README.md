# Small-model baseline: MobileNetV3-small (1.52M params, 640px) vs Muse-Glimmer-30B LoRA, same train_mix25 rows, same verifier. Cells: reward / balanced acc, 3-seed means.
| model | eval | shift_eval | real_holdout | real_holdout_tennis | real_holdout_badminton |
|---|---|---|---|---|---|
| base 30B (1 run) | +0.004 / 0.580 | +0.191 / 0.604 | +0.400 / 0.356 | +0.450 / 0.364 | +0.333 / 0.333 |
| LoRA 30B, seeds 42-44 | +0.926 / 0.954 | +0.852 / 0.920 | +0.329 / 0.623 | +0.333 / 0.427 | +0.322 / 0.556 |
| small, seeds 42-44 | +0.975 / 0.977 | +0.309 / 0.689 | -0.100 / 0.386 | +0.087 / 0.328 | -0.350 / 0.232 |

Small model: 6.4 ms/frame (batch 1, fp32, NVIDIA L4); Modal 3x L4 in parallel, 17 GPU-min total (~$0.23). real_holdout is 28 frames (16 tennis, 12 badminton): treat it as noisy. Full metrics in results.json; rerun with modal_small.py then summarize.py.
