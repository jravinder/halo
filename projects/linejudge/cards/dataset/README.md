---
license: apache-2.0
task_categories:
  - image-to-text
tags:
  - halo-competition
  - synthetic
  - real-labels
  - sports
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*
      - split: test
        path: data/test-*
      - split: shift_eval
        path: data/shift_eval-*
  - config_name: real_train_mix
    data_files: real/real_train_mix.jsonl
  - config_name: real_holdout
    data_files: real/real_holdout.jsonl
---

# Line Judge court frames

This dataset was made for the White Circle Halo Competition. It is released under Apache 2.0. It holds no people's personal data, venue data or customer data.

The final Line Judge adapter trained on 4,000 rows: 3,000 synthetic frames and 1,000 real tennis and badminton rows.

Synthetic part. The deterministic renderer produces 3,000 training frames, 300 held-out eval frames and 300 shift-eval frames for tennis, pickleball and badminton. The shift split uses unseen court palettes and a low oblique camera. Labels come from the 3D contact geometry: `IN` when contact overlaps the line, `OUT` when a visible gap remains, and `REVIEW` when image resolution or motion blur prevents a reliable single-frame call. The generator checks cross-split image hashes and scene parameters for overlap. Each synthetic row has an image, prompt, target JSON answer, sport, camera, true call, signed margin and resolution threshold. The target answer contains only visible-evidence reasoning; geometric values used for verification are separate fields.

Real part. The 1,000 real rows are 570 tennis and 430 badminton rows built from 507 distinct images (near-bounce neighbor frames and light crop augmentation, upsampled to 1,000) in 34 matches (20 tennis, 14 badminton) of [RacketVision](https://huggingface.co/datasets/linfeng302/RacketVision) (Dong et al., AAAI 2026, arXiv:2511.17045, MIT on the dataset card). A further 28 frames (16 tennis, 12 badminton) from 20 other matches are held out for testing; no match is in both sets. Labels are derived from court geometry by `projects/linejudge/real_labels.py`, not from official line calls. RacketVision frames are broadcast footage whose rights are not verified, so this dataset holds labels and pointers only (clip and frame index, call, margin, image hash) and no RacketVision images. `real/real_train_mix.jsonl` holds the exact 1,000 rows the published adapter trained on. `projects/linejudge/prepare_mix.py` rebuilds a comparable set from the public RacketVision release; neighbor-frame extraction depends on the local video decode, so a rebuild is not row-for-row identical.

Generation code and the exact split procedure are in `projects/linejudge/generate_dataset.py`, `projects/linejudge/render.py`, `projects/linejudge/real_labels.py` and `projects/linejudge/prepare_mix.py`.

The dataset is intended for research on calibrated line calls. It cannot establish real-world officiating accuracy. The training recipe uses [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B), an Apache 2.0 base model, through Halo SFT LoRA.
