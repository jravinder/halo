# A Judge That Knows When It Cannot Tell

**Calibrated Single-Frame Line Calling with Muse Glimmer 30B on Halo**

Team lead: @jravinder

---

## 1. The Hook

Every vision-language model will happily call a close tennis ball IN or OUT. Even when the ball is smeared across six pixels of motion blur from a low oblique camera, a base VLM rarely says "I cannot tell." It guesses, with confident prose, and gets the call wrong half the time.

In real officiating, a wrong call is far worse than an escalation. A referee who calls a clear bounce correctly earns trust; a referee who asks for replay review on a razor-thin or blurry bounce protects the match; a referee who guesses on an unresolvable frame and gets it wrong breaks the game.

Line Judge trains `meta-models/Muse-Glimmer-30B` on Halo to do both: call clear bounces `IN` or `OUT` with a signed centimeter margin, and return `REVIEW` whenever pixel scale and motion blur put the bounce inside the frame's physical resolution limit.

---

## 2. Why Line Calls (and Why Escalation Matters)

Single-frame line calling is an ideal testbed for calibrated VLM post-training:

1. **Exact ground truth from geometry.** Unlike open-ended visual QA, a synthetic 3D court gives the exact signed distance (in cm) between the ball's contact patch and the outer edge of the boundary line.
2. **Physical ambiguity, not subjective ambiguity.** At the contact point, the camera's perspective projection has an exact spatial scale (`cm_per_px` along the line normal). Combined with the projected motion blur width (`blur_width_cm`), every frame has a computable physical resolution limit:

   ```text
   threshold_cm = 2.5 * cm_per_px + blur_width_cm
   ```

   If `|margin_cm| < threshold_cm`, no single-frame observer can reliably separate `IN` from `OUT`. The ground-truth call is `REVIEW`.
3. **Asymmetric deterministic reward (no LLM judge).** Every prediction is parsed strictly as JSON:

   ```json
   {"call": "IN|OUT|REVIEW", "margin_cm": 2.4, "reason": "<one sentence>"}
   ```

   | Ground truth | Model predicts `IN` or `OUT` (correct) | Model predicts `IN` or `OUT` (wrong) | Model predicts `REVIEW` | Invalid JSON |
   |---|---:|---:|---:|---:|
   | Clear `IN` / `OUT` | `+1.0` | `-2.0` | `+0.2` | `-1.0` |
   | Ambiguous `REVIEW` | n/a | `-2.0` | `+1.0` | `-1.0` |

   Because a wrong call costs `-2.0`, an overconfident model that guesses on close frames gets punished heavily, while a calibrated model that escalates ambiguous frames earns `+1.0`.

---

## 3. Data: Synthetic Courts, Zero Overlap, Real Shift

We built a self-contained 3D pinhole renderer (`projects/linejudge/render.py`) and generator (`projects/linejudge/generate_dataset.py`) covering three racket/paddle sports that share the public rule that touching any part of the boundary line is `IN`:

- **Tennis:** yellow-green felt ball with seam curve, 4.8-5.4 cm lines.
- **Pickleball:** perforated plastic ball, 4.9-5.3 cm lines.
- **Badminton:** feathered shuttlecock with cork base and conical skirt, 3.8-4.2 cm lines.

Each frame varies camera perspective, court color palette, line width, ball/contact radius, directional motion blur, JPEG quality (38-95), cast and contact shadows, foreground occlusion (net tape, racket edge, post edge), and resolution (448-768 px).

| Split | Frames | Cameras | Court palettes |
|---|---:|---|---|
| `train` | 3,000 | `top_down`, `oblique_baseline`, `oblique_sideline`, `oblique_corner` | 10 seen palettes |
| `eval` | 300 | Same 4 cameras (new seeds) | 10 seen palettes |
| `shift_eval` | 300 | Unseen `oblique_low_wide` (15-22 deg elevation) | 9 unseen palettes |

`generate_dataset.py` verifies `0` overlap across all split pairs on both image SHA-256 hash and canonical parameter tuple.

---

## 4. Method

1. **Zero-shot baseline:** Evaluate `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`) on `eval` and `shift_eval` across 3 seeds (`42,43,44`).
2. **Halo SFT LoRA (vision tower frozen):** Fine-tune on the 3,000 `train` frames using `projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora.yaml` on 1x `B200`:
   - `freeze_vision_tower: true` (keeps the 50-layer vision tower and 3-linear projector unchanged).
   - `lora_r: 64`, `lora_alpha: 128`, targeting only the 52-layer language model's 7 projections (`q/k/v/o_proj`, `gate/up/down_proj`) with Halo's pinned regex.
   - `train_on_completions_only: true` with `assistant_message_template: "<|start|>assistant"` and `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`.
   - 2 epochs, effective batch size 32 (`per_device_train_batch_size: 2`, `gradient_accumulation_steps: 16`), cosine schedule, `lr: 1e-4`, `seed: 42`.
3. **Optional next step (if time):** Offline GRPO on Halo using `verifier.py` directly as the reward function to sharpen the escalation boundary around `|margin_cm| == threshold_cm`.

---

## 5. Results

*GPU baseline and SFT LoRA numbers are `TODO` pending Modal credit confirmation and execution.*

### In-distribution (`eval`, 300 frames, 3 seeds)

| Model / Backend | Mean Reward | Clear Acc | Escalation P / R | Margin MAE (cm) | Valid JSON |
|---|---:|---:|---:|---:|---:|
| Oracle (upper bound) | `+1.000` | `1.000` | `1.000 / 1.000` | `0.00` | `1.000` |
| Always-IN (naive) | `TODO (full 300)` | `TODO` | `0.000 / 0.000` | `TODO` | `1.000` |
| Random (3 seeds) | `TODO (full 300)` | `TODO` | `TODO` | `TODO` | `1.000` |
| Muse-Glimmer-30B (base, zero-shot) | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |
| Muse-Glimmer-30B + SFT LoRA (ours) | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |

### Distribution shift (`shift_eval`, 300 frames, unseen palettes + low camera, 3 seeds)

| Model / Backend | Mean Reward | Clear Acc | Escalation P / R | Margin MAE (cm) | Valid JSON |
|---|---:|---:|---:|---:|---:|
| Oracle (upper bound) | `+1.000` | `1.000` | `1.000 / 1.000` | `0.00` | `1.000` |
| Muse-Glimmer-30B (base, zero-shot) | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |
| Muse-Glimmer-30B + SFT LoRA (ours) | `TODO` | `TODO` | `TODO` | `TODO` | `TODO` |

---

## 6. What Failed and What We Fixed

1. **Color-only IN/OUT ambiguity under shift:** Our first draft relied on two-tone court/apron colors to distinguish in-bounds from out-of-bounds. Under unseen `shift_eval` palettes, neither a human nor a VLM can tell which color is the playing court from color alone. Adding a perpendicular interior court line (corner or service T-junction) strictly on the `x <= 0` side made the in-bounds side geometrically unambiguous regardless of surface color.
2. **Oblique foreshortening on clear OUT frames:** On an oblique camera looking across the line toward the court, a 3D ball centered at `z = 0.92 * r` visually overlaps the white line in 2D even when its ground contact patch is 2 cm outside. Raising the clear-OUT margin floor on oblique views to `max(1.6 * threshold_cm, 0.95 * ball_radius_cm)` fixed visual disagreement on the 24-frame contact sheet.
3. **LoRA target module matching on Muse Glimmer:** A plain module name list (`q_proj`, `gate_proj`, ...) accidentally adapts the vision tower's projections and the attention output gate. Using Halo's pinned regex restricts LoRA strictly to the 52-layer language model's 7 projections while `freeze_vision_tower: true` keeps the tower and projector bit-unchanged.

---

## 7. How to Reproduce

### Regenerate the training dataset

Run these from the checkout with Modal configured. Preparation runs on CPU, renders 3,000 training, 300 evaluation and 300 shift frames, and saves the image-backed Hugging Face DatasetDict to `/mnt/halo/datasets/linejudge_hf` on the `halo-linejudge-runs` volume. The saved splits are `train`, `test` (the normal evaluation split) and `shift_eval`. The training stage mounts the same volume and uses the path in the checked-in recipe. These commands leave the artifacts on the Modal volume.

```bash
modal run projects/linejudge/modal_train.py --stage prepare
modal run projects/linejudge/modal_train.py --stage train --seed 42
```

### Run the timed check

Use one B200 in the Halo Blackwell 1.3.0 image. The manifest’s `run.command` checks the base model on six fixed frames per held-out split, using greedy decoding at seed 42 and a 1,024-new-token cap. The 30-minute budget applies to this check. Four passes at the estimated six minutes each with cached weights leave about six minutes for the initial download. Verify the cold-cache total on a B200 before submission.

### Reproduce the full evaluation

The manifest’s `finetune.eval_command` regenerates 300 `eval` and 300 `shift_eval` frames and scores the LoRA adapter on all 600. Set `LINEJUDGE_ADAPTER_REPO` to the published Hugging Face adapter ID. The command uses seed 42, greedy decoding and a 1,024-new-token cap. To score the base model on the same frames, run the full command with the adapter check and flag removed. The full evaluation is outside the 30-minute timed check.

---

## 8. Platforms Used

- **Modal:** 1x `B200` (180 GB) running `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` via `projects/linejudge/modal_train.py` with a Modal Volume v2 for dataset packaging, 3-seed baseline evaluation, Halo SFT LoRA training, and 3-seed post-trained evaluation. GPU hours and cost: `TODO` after execution.

## 9. Third-Party Materials

- Base model: `meta-models/Muse-Glimmer-30B` (Apache-2.0, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`).
- Training framework: White Circle Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).
- Dataset: 100% synthetic, generated by `projects/linejudge/generate_dataset.py` (no external images or footage).
