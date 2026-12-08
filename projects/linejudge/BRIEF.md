# Line Judge: brief (pair work, doer = agy, reviewer = Claude chief)

Ravi (8 Dec): "make a blog post worthy attempt", "extract the work to neutral public ... without sharing too much internal stuff", "Just set everything up", "Don't wait".
Goal: a name (a write-up people share) and a job signal. Deadline: final code in the public fork by Dec 10, 11:59 PM CET (4:59 PM CT). Track: ft-meta, model meta-models/Muse-Glimmer-30B (vision-language).

## The idea
Teach Muse Glimmer 30B to call a ball IN or OUT from a single frame, and to answer REVIEW when the frame cannot decide.
Story for the write-up: "A judge that knows when it cannot tell." Base VLMs guess confidently on close calls; we train calibrated escalation with a reward a script can check exactly.

## Data (all synthetic, rendered by us, public)
- Render court frames with known geometry: tennis, pickleball, badminton (public rule: ball touching the line is IN).
- Variables: camera (top-down + 3 oblique perspectives), court colours, line width, ball radius, motion blur, JPEG quality, shadow, partial occlusion, resolution 448-768 px.
- Ground truth from geometry: signed margin (cm) between ball contact patch and the line's outer edge. Per-image resolvable threshold = k x (cm per pixel at the contact point) + blur width. |margin| below threshold => REVIEW, else IN/OUT.
- Splits: train 3000, eval 300 (new seeds), shift-eval 300 (unseen court colours + unseen camera angle). Prove zero overlap (image hash + parameter tuple).
- Output asked of the model: JSON {"call": "IN|OUT|REVIEW", "margin_cm": number, "reason": "<one sentence>"}.

## Verifier (deterministic, no LLM judge)
- Correct IN/OUT: +1. Wrong IN/OUT: -2 (a wrong call costs more than an escalation).
- REVIEW on a truly ambiguous frame: +1. REVIEW on a clear frame: +0.2. Invalid JSON: -1.
- Report: accuracy on clear frames, escalation precision/recall, mean reward, margin MAE, per sport, per camera.

## Method
1. Baseline: base Muse Glimmer zero-shot on eval and shift-eval (3 seeds).
2. SFT LoRA (Halo recipe for Muse Glimmer LoRA with image rows; freeze tower) on train with short reasons.
3. If time: offline GRPO with the verifier as reward (Halo has a Muse Glimmer offline GRPO recipe).
Compute: Modal 1x B200/B300 (human-docs/modal.md). DO NOT launch any paid GPU run: write the runner and stop. Reviewer launches after credits are confirmed.

## Deliverables (projects/linejudge/)
render.py, generate_dataset.py, verifier.py (+ tests), eval.py (backends: oracle, always-IN, random, hf), configs/sft-muse-glimmer-30b-linejudge-lora.yaml, modal_train.py, contact_sheet.png (24 frames with labels), README.md.
Fill competition/submission.yaml (track ft-meta, partner_tracks modal) and competition/SUBMISSION.md, numbers left as TODO. Draft docs/linejudge-writeup.md (the blog post: hook, why line calls, the escalation idea, method, results table TODO, what failed).

## Acceptance (reviewer will run these)
- python projects/linejudge/generate_dataset.py --out projects/linejudge/data finishes on CPU in under 10 min.
- pytest projects/linejudge/tests passes; verifier scores oracle = max reward, always-IN and random clearly lower.
- contact_sheet.png shows clear and REVIEW frames that a person agrees with.
- Overlap check prints 0.

## Out of scope / hard rules
- No internal product, customer or venue names, code or data anywhere. No real footage.
- Commit in this worktree only. Do not push, do not create the public fork, do not launch GPU runs.
- Commit often with clear messages; update AGENT_STATUS.md "Pair state" after each milestone.
