# Real held-out audit (28 frames)

Text only. Frame ids only. No images are copied here. The machine-readable copy is `real_holdout_audit.json`. The script that made it was a one-off and lives outside the repo; every number below is in the JSON.

Inputs: `data_real/real_holdout.jsonl` and `results/modal/{baseline,sft_lora_mix25,mix25_s43,mix25_s44}_real_holdout*.json`. Inference is deterministic (std 0 across inference seeds 42/43/44), so each model's `last_seed_detail.frame_outputs` stands for the model. In this file, mix25_s42 is `sft_lora_mix25` (training seed 42). The recomputed point estimates match the reported summaries exactly.

## 1. Label audit

The labels come from geometry (court homography plus the kink in the ball track). Labels were not changed.

| | agree | disagree | can't tell |
|---|---|---|---|
| tennis (16) | 11 | 2 | 3 |
| badminton (12) | 6 | 2 | 4 |
| all (28) | **17 (61%)** | 4 | 7 |

Agreement among the frames I could decide is 17/21 = 81%.

| id | label | margin cm | verdict | reason |
|---|---|---|---|---|
| real_test_00002 | IN | 91.2 | agree | About 1 m inside the right singles sideline. |
| real_test_00003 | IN | 83.1 | agree | Well inside the right sideline. |
| real_test_00004 | IN | 125.1 | agree | In the far service box, well inside the left sideline. |
| real_test_00005 | REVIEW | 4.1 | agree | Blurred ball overlaps the sideline edge. |
| real_train_00000 | IN | 63.7 | agree | Well inside the right sideline. |
| real_train_00001 | IN | 105.8 | agree | About 1 m inside the left sideline. |
| real_train_00002 | REVIEW | -21.5 | agree | Far camera. The ball sits on the baseline. |
| real_train_00006 | OUT | -57.2 | can't tell | Far camera. The ball is 2-5 px past the baseline (about 7 cm per px), close to the REVIEW threshold. |
| real_train_00007 | IN | 97.1 | can't tell | Ball on the far service line at net-tape height. It may be in flight. A LAST SERVE overlay suggests a serve, where the service line decides. |
| real_train_00008 | IN | 112.7 | can't tell | Same clip as 00007, with the same problem. |
| real_train_00009 | IN | 101.2 | disagree | The ball is at or behind the net tape and cannot be resolved. From this frame it should be REVIEW. |
| real_train_00010 | IN | 83.7 | agree | Clearly inside the near left sideline. |
| real_train_00012 | REVIEW | 17.1 | agree | The ball merges with the baseline at the corner. |
| real_train_00013 | REVIEW | 26.5 | disagree | The shown frame has about 60 cm of clear court inside the baseline, so a human calls IN. REVIEW comes from the 53 cm offset between the shown frame and the contact frame. |
| real_train_00024 | IN | 43.8 | agree | Just inside or touching the baseline. Touching is IN. |
| real_train_00025 | IN | 43.3 | agree | Just inside the baseline. |
| real_badminton_test_00000 | REVIEW | -51.2 | agree | Shuttle not visible. |
| real_badminton_test_00001 | IN | 78.7 | can't tell | Shuttle at net-tape height next to a lunging player. It is in flight, not landing. |
| real_badminton_test_00002 | REVIEW | 12.5 | agree | Shuttle at the back line beside the racket. |
| real_badminton_test_00003 | OUT | -90.8 | agree | Clearly beyond the back line. Low confidence that it is on the floor. |
| real_badminton_test_00004 | OUT | -81.0 | can't tell | Over the surround while the far player lunges at the net. It looks airborne. |
| real_badminton_train_00000 | OUT | -106.9 | disagree | The shuttle is large and sharp just above the net player's racket. This is a racket hit, not a landing. |
| real_badminton_train_00003 | OUT | -29.1 | agree | Singles. The shuttle is between the singles and doubles sidelines. |
| real_badminton_train_00004 | OUT | -77.0 | agree | Beyond the outer sideline (doubles match). Low confidence that it has landed. |
| real_badminton_train_00005 | OUT | -80.4 | agree | Same match and score as 00004. Same call and caveat. |
| real_badminton_train_00007 | IN | 9.1 | disagree | The shuttle overlaps the line at the net tape. A 9 cm margin against a 6 cm threshold is not a clear call, so it should be REVIEW. |
| real_badminton_train_00012 | IN | 35.4 | can't tell | Shuttle at the net beside a lunging racket. It is a hit in the air. |
| real_badminton_train_00015 | IN | 73.8 | can't tell | Shuttle just after a swing. It looks in flight. |

Systemic label issues:
- **Badminton: shuttles do not bounce.** The track kink is often a racket hit, not a landing. In 6 of 12 badminton frames the shuttle looks airborne, so the margin projected to the ground plane is not meaningful.
- **Tennis:** two frames from one clip look like serves (00007/00008). The labeler checks only sidelines and baselines, never the service line.
- **real_train_00013:** REVIEW is driven by the offset between the shown frame and the contact frame, not by what the image shows.
- **Not independent:** 00007/00008 come from one clip, and badminton train 00004/00005 come from one match at the same score. The effective n is below 28.

## 2. Error analysis

Base calls REVIEW on 27/28 frames, which is never wrong. The table lists every frame where any adapter made a wrong IN/OUT call or missed a REVIEW.

| id | sport | truth | s42 | s43 | s44 | kind | cause | my audit |
|---|---|---|---|---|---|---|---|---|
| real_train_00006 | tennis | OUT | IN | IN | IN | wrong side | far camera, margin of a few px | can't tell |
| real_badminton_train_00007 | badminton | IN | IN | OUT | OUT | wrong side | shuttle on the line at the net tape | disagree (REVIEW) |
| real_badminton_train_00004 | badminton | OUT | REVIEW | OUT | IN | wrong side | faint, far, likely airborne shuttle | agree (low conf) |
| real_train_00013 | tennis | REVIEW | IN | IN | IN | missed REVIEW | ball clearly inside in the shown frame | disagree (IN) |
| real_test_00005 | tennis | REVIEW | IN | REVIEW | IN | missed REVIEW | blurred ball on the sideline edge | agree |
| real_badminton_test_00002 | badminton | REVIEW | REVIEW | OUT | OUT | missed REVIEW | shuttle airborne at the racket on the back line | agree |
| real_badminton_test_00000 | badminton | REVIEW | REVIEW | REVIEW | IN | missed REVIEW | shuttle occluded | agree |

Grouped causes (frame count):
1. **Label doubt: 3 of 7** (00013, badminton 00007, 00006). Each of these frames sits at the label's threshold or uses a frame that does not show the contact.
2. **Shuttle occluded or airborne: 3 of 7** (badminton test 00000, test 00002, train 00004). All three are badminton, and two of them are s44 only.
3. **Blur on the line: 1 of 7** (00005).

On the 17 frames I agree with, mix25_s42 and s43 make **0** wrong IN/OUT calls. s44 makes 1.

## 3. 95% bootstrap CIs

Settings: 10k resamples of frames, percentile interval. The reward uses the verifier table.

All 28 frames:

| model | balanced acc | clear-frame wrong rate | reward |
|---|---|---|---|
| base | 0.356 [0.333, 0.407] | 0.000 [0, 0] | 0.400 [0.286, 0.543] |
| mix25_s42 | 0.702 [0.493, 0.886] | 0.045 [0, 0.150] | 0.564 [0.193, 0.864] |
| mix25_s43 | 0.664 [0.469, 0.838] | 0.091 [0, 0.231] | 0.371 [-0.029, 0.721] |
| mix25_s44 | 0.505 [0.306, 0.704] | 0.136 [0, 0.292] | 0.050 [-0.407, 0.479] |
| 3-seed mean | 0.623 [0.458, 0.777] | 0.091 [0, 0.212] | 0.329 [-0.026, 0.638] |

Paired difference, 3-seed mean minus base:

| frames | balanced acc | clear-frame wrong rate | reward |
|---|---|---|---|
| all 28 | +0.268 [+0.096, +0.424] | +0.091 [0, +0.206] | -0.071 [-0.493, +0.291] |
| 17 agree-only | +0.347 [+0.148, +0.526] | +0.028 [0, +0.091] | +0.039 [-0.424, +0.431] |

Agree-only subset (17 frames: 8 IN, 4 OUT, 5 REVIEW):

| model | balanced acc | clear-frame wrong rate | reward |
|---|---|---|---|
| base | 0.375 | 0.000 | 0.482 |
| mix25_s42 | 0.683 | 0.000 | 0.635 |
| mix25_s43 | 0.850 | 0.000 | 0.729 |
| mix25_s44 | 0.633 | 0.083 | 0.200 |
| 3-seed mean | 0.722 [0.540, 0.889] | 0.028 [0, 0.091] | 0.522 [0.157, 0.820] |

## What this means for the headline

- **The balanced-accuracy claim holds** (0.36 to 0.62, 3-seed mean). The paired gain is +0.27 [0.10, 0.42], which excludes 0, and it grows on the clean-label subset.
- **The reward does not beat base on real frames.** The difference is -0.07 [-0.49, +0.29]. The post already avoids this claim, and the post is correct to avoid it.
- The 28-frame real clear-frame wrong rate is **9% [0, 21%]** for the 3-seed mean. Do not set it beside the 1.8% synthetic number as if they were comparable. Most real wrong calls fall on frames whose labels are doubtful.
- **The badminton labels are the weak point.** Half the badminton frames show an airborne shuttle. Before any claim that is specific to real-world badminton, hand-check those frames or restrict the labels to landings.
- **n is small and frames are correlated.** Every per-model CI is about ±0.2 wide.
