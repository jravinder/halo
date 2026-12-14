"""Modal runner for Line Judge on Halo (1x B200, Blackwell 1.3.0 image).

Stages (invoke with `modal run projects/linejudge/modal_train.py --stage <stage>`):
  - prepare:  Generate 3000/300/300 synthetic frames and save an HF DatasetDict on the Volume.
  - baseline: Run zero-shot Muse-Glimmer-30B evaluation (3 seeds) on eval and shift_eval.
  - train:    Run Halo SFT LoRA (vision tower frozen) on 1x B200.
  - eval:     Run trained LoRA adapter evaluation (3 seeds) on eval and shift_eval.

Prerequisites (see human-docs/modal.md):
  modal setup
  modal secret create huggingface-secret HF_TOKEN=hf_...   # only to push; then set HALO_HF_SECRET=1
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "halo-linejudge-b200"
VOLUME_NAME = "halo-linejudge-runs"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Match the submission eval; the base model can spend more than 128 tokens in reasoning.
DEFAULT_MAX_NEW_TOKENS = 1024
DATA_DIR = Path("/mnt/halo/datasets/linejudge_raw")
REAL_DIR = Path("/mnt/halo/datasets/linejudge_real")
RV_RAW_DIR = Path("/mnt/halo/racketvision_raw")
HF_DATASET_DIR = Path("/mnt/halo/datasets/linejudge_hf")
CHECKPOINT_DIR = Path("/mnt/halo/checkpoints/sft-muse-glimmer-30b-linejudge-lora")
EVAL_DIR = Path("/mnt/halo/eval")
CONFIG_PATH = Path("/workspace/projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora.yaml")
MIX_VARIANTS = ("mix15", "mix25", "mix40")

app = modal.App(APP_NAME)

# The base model is public, so training and eval need no token. Set HALO_HF_SECRET=1
# (after `modal secret create huggingface-secret HF_TOKEN=...`) only to push to the Hub.
HF_SECRETS = [modal.Secret.from_name("huggingface-secret")] if os.environ.get("HALO_HF_SECRET") else []

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    # The image's /workspace predates this checkout (no Muse Glimmer effort template); judges run
    # a clean checkout on the image, so overlay the checkout's code the same way.
    .add_local_dir("halo", remote_path="/workspace/halo", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("scripts", remote_path="/workspace/scripts", ignore=["__pycache__", "*.pyc"])
    .add_local_dir("jinja-templates", remote_path="/workspace/jinja-templates")
    .add_local_dir(
        "projects/linejudge",
        remote_path="/workspace/projects/linejudge",
        ignore=["data", "data_real/images", "eval_out", "__pycache__", "*.pyc"],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for d in (
        Path("/mnt/halo/hf/datasets"),
        Path("/mnt/halo/tmp"),
        DATA_DIR,
        REAL_DIR,
        RV_RAW_DIR,
        HF_DATASET_DIR,
        CHECKPOINT_DIR,
        EVAL_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def _variant_paths(variant: str) -> tuple[Path, Path, Path]:
    if not variant:
        return CONFIG_PATH, HF_DATASET_DIR, CHECKPOINT_DIR
    if variant not in MIX_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {MIX_VARIANTS}")
    cfg = Path(f"/workspace/projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora-{variant}.yaml")
    ds_dir = Path(f"/mnt/halo/datasets/linejudge_hf_{variant}")
    ckpt_dir = Path(f"/mnt/halo/checkpoints/sft-muse-glimmer-30b-linejudge-lora-{variant}")
    return cfg, ds_dir, ckpt_dir


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=HF_SECRETS,
    timeout=3600,
)
def prepare_dataset(
    train_n: int = 3000,
    eval_n: int = 300,
    shift_n: int = 300,
    hub_dataset_id: str | None = None,
    build_mixes: bool = True,
) -> str:
    """Generate synthetic frames + real_train/real_holdout mixes from public sources and save HF DatasetDicts."""
    from datasets import Dataset, DatasetDict, Sequence
    from datasets import Image as HFImage

    _ensure_dirs()
    os.chdir("/workspace")

    if not (DATA_DIR / "train.jsonl").exists() or not (DATA_DIR / "eval.jsonl").exists():
        subprocess.run(
            [
                "python3",
                "projects/linejudge/generate_dataset.py",
                "--out",
                str(DATA_DIR),
                "--train-n",
                str(train_n),
                "--eval-n",
                str(eval_n),
                "--shift-n",
                str(shift_n),
                "--workers",
                "8",
            ],
            check=True,
        )

    def _to_hf_from_jsonl(jsonl_path: Path, base_dir: Path | None) -> Dataset:
        rows = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                imgs = [
                    p if Path(p).is_absolute() or base_dir is None else str(base_dir / p)
                    for p in rec["images"]
                ]
                rows.append(
                    {
                        "id": rec["id"],
                        # Arrow needs one content shape: plain-string content becomes one text part.
                        "messages": [
                            {
                                "role": m["role"],
                                "content": [{"type": "text", "text": m["content"]}]
                                if isinstance(m["content"], str)
                                else m["content"],
                            }
                            for m in rec["messages"]
                        ],
                        "images": imgs,
                        "reasoning_effort": "low",
                        "sport": rec["sport"],
                        "camera": rec["camera"],
                        "ground_truth": rec["ground_truth"],
                        "margin_cm": float(rec["margin_cm"]),
                        "threshold_cm": float(rec["threshold_cm"]),
                    }
                )
        ds = Dataset.from_list(rows)
        return ds.cast_column("images", Sequence(HFImage()))

    eval_ds = _to_hf_from_jsonl(DATA_DIR / "eval.jsonl", DATA_DIR)
    shift_ds = _to_hf_from_jsonl(DATA_DIR / "shift_eval.jsonl", DATA_DIR)

    if not build_mixes:
        ds_dict = DatasetDict(
            {
                "train": _to_hf_from_jsonl(DATA_DIR / "train.jsonl", DATA_DIR),
                "test": eval_ds,
                "shift_eval": shift_ds,
            }
        )
        ds_dict.save_to_disk(str(HF_DATASET_DIR))
        if hub_dataset_id:
            ds_dict.push_to_hub(hub_dataset_id, private=True)
        volume.commit()
        return str(HF_DATASET_DIR)

    # prepare_mix needs OpenCV; install it in this container only so the pinned train/eval image stays unchanged.
    subprocess.run(["pip", "install", "--no-deps", "opencv-python-headless"], check=True)
    subprocess.run(
        [
            "python3",
            "projects/linejudge/prepare_mix.py",
            "--data-real",
            "projects/linejudge/data_real",
            "--out-real",
            str(REAL_DIR),
            "--raw",
            str(RV_RAW_DIR),
            "--materialize-all",
            "--download-train-clips",
            "--aug-variants",
            "4",
            "--synth-train",
            str(DATA_DIR / "train.jsonl"),
            "--real-fractions",
            "mix15:0.15,mix25:0.25,mix40:0.40",
            "--out-mix",
            str(DATA_DIR),
            "--seed",
            "42",
        ],
        check=True,
    )

    real_holdout_ds = _to_hf_from_jsonl(REAL_DIR / "real_holdout.jsonl", REAL_DIR)
    saved = []
    for variant in MIX_VARIANTS:
        _, ds_dir, _ = _variant_paths(variant)
        ds_dict = DatasetDict(
            {
                "train": _to_hf_from_jsonl(DATA_DIR / f"train_{variant}.jsonl", None),
                "test": eval_ds,
                "shift_eval": shift_ds,
                "real_holdout": real_holdout_ds,
            }
        )
        ds_dict.save_to_disk(str(ds_dir))
        saved.append(str(ds_dir))

    volume.commit()
    return ",".join(saved)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=HF_SECRETS,
    timeout=4 * 3600,
)
def train_sft(
    hub_model_id: str | None = None,
    max_steps: int = -1,
    seed: int = 42,
    variant: str = "",
) -> int:
    """Run Halo SFT LoRA on 1x B200 using the selected variant config and dataset."""
    _ensure_dirs()
    os.chdir("/workspace")
    cfg_path, ds_dir, ckpt_dir = _variant_paths(variant)
    if seed != 42:
        # Extra seeds get their own folder so parallel runs do not overwrite seed 42.
        ckpt_dir = ckpt_dir.with_name(f"{ckpt_dir.name}-s{seed}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3",
        "scripts/training/sft.py",
        str(cfg_path),
        f"--output_dir={ckpt_dir}",
        f"--seed={seed}",
        "--report_to=none",
    ]
    if not variant:
        # Halo's parser rejects --dataset for str | list fields; mix configs carry their Volume path in YAML.
        cmd.insert(3, f"--dataset={ds_dir}")
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])

    proc = subprocess.run(cmd, check=False)
    volume.commit()
    return proc.returncode


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=HF_SECRETS,
    timeout=4 * 3600,
)
def eval_model(
    adapter: str | None = None,
    seeds: str = "42,43,44",
    tag: str = "baseline",
    temperature: float = 0.0,
    max_samples: int = 0,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    split: str = "both",
    data_dir: str = "",
) -> dict:
    """Evaluate base Muse-Glimmer-30B or a trained LoRA adapter on eval and shift_eval."""
    _ensure_dirs()
    os.chdir("/workspace")

    out_json = EVAL_DIR / f"{tag}.json"
    resolved_data_dir = data_dir or (str(REAL_DIR) if split == "real_holdout" else str(DATA_DIR))
    cmd = [
        "python3",
        "projects/linejudge/eval.py",
        "--data",
        resolved_data_dir,
        "--split",
        split,
        "--backend",
        "hf",
        "--seeds",
        seeds,
        "--temperature",
        str(temperature),
        "--out",
        str(out_json),
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    if max_samples > 0:
        cmd.extend(["--max-samples", str(max_samples)])
    cmd.extend(["--max-new-tokens", str(max_new_tokens)])

    subprocess.run(cmd, check=True)
    volume.commit()
    return json.loads(out_json.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    stage: str = "prepare",
    variant: str = "",
    hub_dataset_id: str = "",
    hub_model_id: str = "",
    adapter: str = "",
    seeds: str = "42,43,44",
    max_steps: int = -1,
    seed: int = 42,
    max_samples: int = 0,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    split: str = "both",
    data_dir: str = "",
    tag: str = "",
) -> None:
    if stage == "prepare":
        path = prepare_dataset.remote(hub_dataset_id=hub_dataset_id or None)
        print(f"Prepared HF dataset(s) at {path}")
    elif stage == "baseline":
        tag_default = ("baseline_frames" if max_samples else "baseline") + ("" if split == "both" else f"_{split}")
        rep = eval_model.remote(
            adapter=None, seeds=seeds, tag=f"{tag}_base" if tag else tag_default,
            max_samples=max_samples, max_new_tokens=max_new_tokens, split=split, data_dir=data_dir,
        )
        print(json.dumps(rep, indent=2)[:6000])
    elif stage == "train":
        rc = train_sft.remote(
            hub_model_id=hub_model_id or None,
            max_steps=max_steps,
            seed=seed,
            variant=variant,
        )
        if rc != 0:
            raise SystemExit(rc)
    elif stage == "eval":
        _, _, default_ckpt = _variant_paths(variant)
        adapter_path = adapter or str(default_ckpt)
        default_tag = f"sft_lora_{variant}_{split}" if variant else ("sft_lora_frames" if max_samples else "sft_lora")
        rep = eval_model.remote(
            adapter=adapter_path, seeds=seeds,
            tag=f"{tag}_lora" if tag else default_tag,
            max_samples=max_samples, max_new_tokens=max_new_tokens, split=split, data_dir=data_dir,
        )
        print(json.dumps(rep["splits"], indent=2))
    else:
        raise SystemExit(f"Unknown stage: {stage}. Use prepare | baseline | train | eval.")
