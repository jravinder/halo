---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-30B
tags:
  - halo-competition
  - image-text-to-text
  - lora
---

# Line Judge Muse Glimmer 30B LoRA

This adapter was trained for the White Circle Halo Competition. It adapts [Meta's Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B), revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, which is licensed under Apache 2.0. The adapter is released under Apache 2.0.

**In one line:** on 131 real tennis and badminton frames from 31 matches it never saw, the base model answered REVIEW 122 times and called 4 of the 98 clear frames right. With this adapter, the three training seeds call 59 to 75 of those 98 right (this repository's seed 42: 75, with 9 wrong IN/OUT calls).

Halo SFT LoRA trained the language tower on 4,000 single-frame court bounces: 3,000 deterministic synthetic frames and 1,000 real tennis and badminton rows (570 tennis, 430 badminton; 507 distinct images, some upsampled) from 34 matches of the public RacketVision dataset (MIT), labeled from court geometry. The adapter returns JSON with `call` (`IN`, `OUT`, or `REVIEW`), `margin_cm`, and a one-sentence `reason`. Its intended use is research on calibrated line calls. It has not been validated for officiating decisions.

Across three training seeds (42, 43, 44), evaluation on 300 held-out synthetic frames and 300 shifted-camera frames with greedy decoding measured a combined verifier reward of +0.8889 (base model +0.0974). Wrong IN/OUT calls fell from 31% to 1.8% on eval and from 23% to 4.0% on the shifted split. On 28 held-out real frames from 20 unseen matches, balanced accuracy rose from 0.36 to 0.62; the base model answers REVIEW on 27 of 28, while this adapter calls 12 to 17 of 22 clear frames right but still makes 3 to 7 wrong calls, so real-frame reward varies by seed. On a larger held-out set of 131 frames from 31 unseen matches, balanced accuracy rises from 0.32 to 0.62 to 0.69 across seeds; badminton frames fail a strict landing check, so real-frame landing claims are tennis only. This repository holds the seed 42 adapter. The verifier awards +1 for a correct call or appropriate REVIEW, +0.2 for REVIEW on a clear frame, -2 for a wrong call, and -1 for invalid JSON. 

Training data, generation code, verifier, and evaluation command are in `projects/linejudge/` of the competition repository. Real frames are rebuilt from RacketVision by script and are not redistributed. Use the base model's own card for its broader capabilities and limitations.
