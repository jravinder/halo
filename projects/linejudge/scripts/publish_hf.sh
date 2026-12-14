#!/usr/bin/env bash
# Publish the Line Judge LoRA adapter and dataset to public Hugging Face repos.
#
# DRY RUN BY DEFAULT: prints every Hub/Modal command and runs none of them.
# The only thing a dry run does is build the local real-label folder in the
# stage dir and run the image guard on it. Pass --yes to run for real, and only
# after the team lead has said go.
#
# What the dataset repo gets:
#   data/       synthetic train/test/shift_eval parquet with images (we own them)
#   real/       JSONL labels and pointers for the real RacketVision rows, NO images:
#                 real_train_mix.jsonl    the 1,000 real rows in the 4,000-row train mix
#                 real_holdout.jsonl      the 28 held-out real test frames
#   README.md   cards/dataset/README.md
# A guard stops the run if any image file, or any file whose bytes match an
# image under data_real/images, would go into real/.
#
# Usage:
#   bash projects/linejudge/scripts/publish_hf.sh --user <hf-username> [--yes]
#   Optional: --model-repo NAME (default linejudge-muse-glimmer-30b-lora)
#             --dataset-repo NAME (default linejudge-court-frames)
#             --stage DIR (default /tmp/linejudge_publish)
#
# Needs: modal (logged in), hf (run `hf auth login` yourself first), python3 with datasets.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"      # projects/linejudge
VOLUME="halo-linejudge-runs"
CKPT="/checkpoints/sft-muse-glimmer-30b-linejudge-lora-mix25/checkpoint-250"  # final: 25% real mix, seed 42
DATA="/datasets/linejudge_hf"
DATA_RAW="/datasets/linejudge_raw"  # train_mix25.jsonl: the exact 4,000 rows the final adapter trained on
# Adapter files to publish. scheduler.pt and the trainer's own README stay behind.
ADAPTER_FILES=(adapter_config.json adapter_model.safetensors chat_template.jinja
               processor_config.json tokenizer.json tokenizer_config.json trainer_state.json)

HF_USER=""; MODEL_NAME="linejudge-muse-glimmer-30b-lora"; DATASET_NAME="linejudge-court-frames"
STAGE="/tmp/linejudge_publish"; YES=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) HF_USER="$2"; shift 2 ;;
    --model-repo) MODEL_NAME="$2"; shift 2 ;;
    --dataset-repo) DATASET_NAME="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --yes) YES=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$HF_USER" ]] || HF_USER="<hf-username>"
MODEL_REPO="$HF_USER/$MODEL_NAME"
DATASET_REPO="$HF_USER/$DATASET_NAME"

if [[ $YES -eq 1 && "$HF_USER" == "<hf-username>" ]]; then
  echo "--yes needs --user" >&2; exit 2
fi

run() {
  printf '+ %s\n' "$*"
  if [[ $YES -eq 1 ]]; then "$@"; fi
}

if [[ $YES -eq 1 ]]; then echo "== REAL RUN: this creates PUBLIC repos ==";
else echo "== DRY RUN: nothing runs. Add --yes for real. =="; fi
echo "model repo:   https://huggingface.co/$MODEL_REPO"
echo "dataset repo: https://huggingface.co/datasets/$DATASET_REPO"
echo

echo "# 1. Check the HF login"
run hf auth whoami

echo "# 2. Download the adapter from the Modal volume"
run mkdir -p "$STAGE/model" "$STAGE/raw_ckpt"
for f in "${ADAPTER_FILES[@]}"; do
  run modal volume get --force "$VOLUME" "$CKPT/$f" "$STAGE/raw_ckpt/$f"
done
run cp "$HERE/cards/model/README.md" "$STAGE/model/README.md"
for f in "${ADAPTER_FILES[@]}"; do
  run cp "$STAGE/raw_ckpt/$f" "$STAGE/model/$f"
done

echo "# 3. Download the dataset from the Modal volume"
run modal volume get --force "$VOLUME" "$DATA" "$STAGE/"

echo "# 3b. Check the synthetic dataset holds no real rows"
run python3 -c "from datasets import load_from_disk; d=load_from_disk('$STAGE/linejudge_hf'); assert set(d) <= {'train','test','shift_eval'}, set(d); assert all(c != 'broadcast_real' for s in d.values() for c in s['camera']), 'real rows in synthetic dataset'; print('synthetic dataset OK:', {k: len(v) for k, v in d.items()})"

echo "# 3c. Build the real label/pointer folder from the EXACT training rows on the volume (read-only fetch, runs in dry run too)"
REAL_OUT="$STAGE/dataset_real"
rm -rf "$REAL_OUT"; mkdir -p "$REAL_OUT"
modal volume get --force "$VOLUME" "$DATA_RAW/train_mix25.jsonl" "$STAGE/train_mix25.jsonl" >/dev/null
python3 - "$HERE" "$REAL_OUT" "$STAGE/train_mix25.jsonl" <<'PY'
import json, sys, hashlib
from pathlib import Path
here, out, mixf = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

def pointer(r):
    r = dict(r)
    for k in ("images", "messages", "prompt"):  # file paths and the chat copy; image_path + image_sha256 stay as the pointer
        r.pop(k, None)
    return r

rows = [json.loads(l) for l in mixf.read_text().splitlines() if l.strip()]
assert len(rows) == 4000, len(rows)
mix = [r for r in rows if r["domain"] == "real"]
assert len(mix) == 1000, len(mix)
holdout = [json.loads(l) for l in (here / "data_real" / "real_holdout.jsonl").read_text().splitlines() if l.strip()]
frozen = json.loads((here / "data_real" / "real_holdout_sha256.json").read_text())
print("  holdout sha file keys:", list(frozen)[:3])
assert not ({r["image_sha256"] for r in mix} & {r["image_sha256"] for r in holdout}), "train/holdout image overlap"
for name, rs in (("real_train_mix", mix), ("real_holdout", holdout)):
    with (out / f"{name}.jsonl").open("w") as f:
        for r in rs:
            f.write(json.dumps(pointer(r), ensure_ascii=True) + "\n")
    print(f"  {name}.jsonl: {len(rs)} rows")
PY

echo "# 3d. Guard: no RacketVision image may be uploaded"
python3 - "$HERE/data_real/images" "$REAL_OUT" <<'PY'
import hashlib, sys
from pathlib import Path
img_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
IMG = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
real_hashes = {sha(p) for p in img_dir.rglob("*") if p.is_file()} if img_dir.exists() else set()
bad = []
files = sorted(p for p in out.rglob("*") if p.is_file())
for p in files:
    if p.suffix.lower() in IMG or p.suffix.lower() != ".jsonl" or sha(p) in real_hashes:  # images, anything not JSONL, renamed copies
        bad.append(p)
if bad:
    print("REFUSING TO PUBLISH: image or non-JSONL files in the real upload folder:", file=sys.stderr)
    for p in bad:
        print("  ", p, file=sys.stderr)
    sys.exit(1)
print(f"  guard OK: {len(files)} JSONL files, 0 images ({len(real_hashes)} local data_real images checked)")
for p in files:
    print("   upload:", p.name)
PY

echo "# 4. Create the public repos"
run hf repos create "$MODEL_REPO" --repo-type model --public --exist-ok
run hf repos create "$DATASET_REPO" --repo-type dataset --public --exist-ok

echo "# 5. Upload the adapter with its card"
run hf upload "$MODEL_REPO" "$STAGE/model" . --repo-type model \
    --commit-message "Line Judge LoRA adapter, 25% real mix, seed 42, checkpoint-250"

echo "# 6. Push the synthetic dataset (parquet), the real labels (JSONL only), then our card"
run python3 -c "from datasets import load_from_disk; load_from_disk('$STAGE/linejudge_hf').push_to_hub('$DATASET_REPO', private=False)"
run hf upload "$DATASET_REPO" "$REAL_OUT" real --repo-type dataset --include "*.jsonl" \
    --commit-message "Real RacketVision-derived labels and pointers (no images)"
run hf upload "$DATASET_REPO" "$HERE/cards/dataset/README.md" README.md --repo-type dataset \
    --commit-message "Dataset card"

echo
echo "# Next (by hand): put these in competition/submission.yaml"
echo "#   finetune.checkpoint: https://huggingface.co/$MODEL_REPO"
echo "#   finetune.dataset:    https://huggingface.co/datasets/$DATASET_REPO"
echo "#   eval_command ADAPTER_REPO -> $MODEL_REPO"
echo "#   training config dataset path -> $DATASET_REPO"
