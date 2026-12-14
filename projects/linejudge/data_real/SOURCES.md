# data_real: real broadcast tennis and badminton frames for Line Judge

## Source
- Dataset: RacketVision, https://huggingface.co/datasets/linfeng302/RacketVision
- Licence: MIT on the dataset card (checked 9 Dec 2026). The clips are broadcast tennis and
  badminton footage. The rights to the footage itself are NOT verified. For this reason `images/`
  (base crops, neighbor crops and augmented copies) is in `.gitignore` and is never committed or
  published. The JSONL files hold only labels and pointers (clip, frame, call, margin, image hash).
  `scripts/publish_hf.sh` uploads only these JSONL files and stops if any image would go up.
- Used: tennis and badminton clip videos, sparse human ball/shuttle labels
  (`<sport>/all/<match>/csv/<rally>_ball.csv`), per-frame ball/shuttle predictions
  (`<sport>/interp_ball/<match>/<rally>/results.csv`), and clip splits
  (`<sport>/info/{train,val,test}.json`).
- Citation:
  Dong, Yang, Wu, Wang, Hou, Zhong, Sun. "Racket Vision: A Multiple Racket Sports Benchmark for
  Unified Ball and Racket Analysis." AAAI 2026. arXiv:2511.17045.

## Splits and counts
`real_eval.jsonl` (66 frames: 38 tennis, 28 badminton) is the full labelled pool from the four
RacketVision splits below. `prepare_mix.py` (seed 42) then split it by match into a training part
and a held-out test part. No match is in both; `real_holdout_sha256.json` freezes the split.

| File | Use | Rows | Tennis | Badminton | Matches | IN | OUT | REVIEW |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `real_train_grown.jsonl` | training pool | 715 | 495 | 220 | 34 | 430 | 115 | 170 |
| `real_holdout.jsonl` | held-out test | 28 | 16 | 12 | 20 (9 tennis, 11 badminton) | 15 | 7 | 6 |

- `real_train_grown` = 38 base frames (22 tennis, 16 badminton) + 105 near-bounce neighbor frames
  (+-1..2 frames, same strict label rules) + 572 light-augmented copies (crop jitter, scale,
  brightness, JPEG). Neighbors and augmentation were made for training frames only.
- The final adapter trained on 4,000 rows: 3,000 synthetic + 1,000 real rows upsampled from
  `real_train_grown` (400 IN, 350 OUT, 250 REVIEW; 566 tennis, 434 badminton). This is the mix25
  variant of `prepare_mix.py`.
- `real_holdout` frames, their matches and their image hashes are never seen in training.

Source counts behind `real_eval.jsonl` (before the match split):

| File / Split | Sport | Clips | Court fit OK | Frames | IN | OUT | REVIEW |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_train.jsonl` | tennis | 350 | 213 | 28 | 18 | 2 | 8 |
| `real_test.jsonl` | tennis | 81 | 53 | 10 | 9 | 0 | 1 |
| `real_badminton_train.jsonl` | badminton | 374 | 353 | 23 | 8 | 12 | 3 |
| `real_badminton_test.jsonl` | badminton | 87 | 77 | 5 | 1 | 2 | 2 |
| **`real_eval.jsonl` (combined)** | **tennis + badminton** | **892** | **696** | **66** | **36** | **16** | **14** |

## Top drop reasons (same rules and thresholds across both sports)
- Tennis (`real_train` + `real_test`, 431 clips): `serve` 167, `court_fit_failed` 165 clips, `near_player` 144, `far_from_line` 70, `no_court_window` 21, `shown_ball_far_from_contact` 6, `doubles sideline` 2.
- Badminton (`real_badminton_train` + `real_badminton_test`, 461 clips): `near_player` 192, `far_from_line` 70, `court_fit_failed` 31 clips, `shown_ball_far_from_contact` 13, `doubles sideline` 8, `no_court_window` 4.

## Label rule (geometry, no official calls exist)
Built by `real_labels.py` (read its docstring). In short:
1. Court homography per clip (or per 5 s window) from the median frame using ITF tennis or BWF
   badminton dimensions; kept only if at least 90% of projected court-line samples land on white
   line pixels and the line residual is at most 2 px.
2. Bounce/contact = a 20-95 degree bend in the per-frame ball/shuttle track that one smooth
   quadratic cannot fit, agreeing with a human label within 8 frames, with no player at the contact
   point. The first bounce in a tennis clip (the serve) is skipped. Doubles clips use baselines only.
3. Contact = intersection of incoming and outgoing track lines, shifted down one radius, projected
   to the court. `margin_cm` = distance from contact patch to the outer edge of the nearest singles
   boundary line (+ inside).
4. `threshold_cm = 2.5 * cm_per_px + offset_cm + fit_cm`. `|margin_cm| < threshold_cm` -> `REVIEW`;
   otherwise `IN` / `OUT`.
5. Kept only if `|margin_cm| <= 150 cm`. Image = 640x640 native crop around the contact, from the
   frame nearest contact, with a deterministic offset.

## Known limits
- A derived geometric label is not an official line call.
- Review contact sheet is saved locally at `data_real/images/real_eval_contact_sheet.png` (git-ignored).
