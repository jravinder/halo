"""Modal runner for Line Judge on Halo (1x B200, Blackwell 1.3.0 image).

Stages (invoke with `modal run projects/linejudge/modal_train.py --stage <stage>`):
  - prepare:  Generate 3000/300/300 synthetic frames and save an HF DatasetDict on the Volume.
  - baseline: Run zero-shot Muse-Glimmer-30B evaluation (3 seeds) on eval and shift_eval.
  - train:    Run Halo SFT LoRA (vision tower frozen) on 1x B200.
  - eval:     Run trained LoRA adapter evaluation (3 seeds) on eval and shift_eval.

Prerequisites (see human-docs/modal.md):
  modal setup
  modal secret create huggingface-secret HF_TOKEN=hf_...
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
DATA_DIR = Path("/mnt/halo/datasets/linejudge_raw")
HF_DATASET_DIR = Path("/mnt/halo/datasets/linejudge_hf")
CHECKPOINT_DIR = Path("/mnt/halo/checkpoints/sft-muse-glimmer-30b-linejudge-lora")
EVAL_DIR = Path("/mnt/halo/eval")
CONFIG_PATH = Path("/workspace/projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora.yaml")

app = modal.App(APP_NAME)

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
    .add_local_dir(
        "projects/linejudge",
        remote_path="/workspace/projects/linejudge",
        ignore=["data", "eval_out", "__pycache__", "*.pyc"],
    )
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for d in (
        Path("/mnt/halo/hf/datasets"),
        Path("/mnt/halo/tmp"),
        DATA_DIR,
        HF_DATASET_DIR,
        CHECKPOINT_DIR,
        EVAL_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def prepare_dataset(
    train_n: int = 3000,
    eval_n: int = 300,
    shift_n: int = 300,
    hub_dataset_id: str | None = None,
) -> str:
    """Generate synthetic frames on CPU and save a Halo-ready HF DatasetDict to the Volume."""
    from datasets import Dataset, DatasetDict, Sequence
    from datasets import Image as HFImage

    _ensure_dirs()
    os.chdir("/workspace")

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

    def _to_hf_split(split_name: str) -> Dataset:
        rows = []
        with (DATA_DIR / f"{split_name}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                rows.append(
                    {
                        "id": rec["id"],
                        "messages": rec["messages"],
                        "images": [str(DATA_DIR / p) for p in rec["images"]],
                        "sport": rec["sport"],
                        "camera": rec["camera"],
                        "ground_truth": rec["ground_truth"],
                        "margin_cm": rec["margin_cm"],
                        "threshold_cm": rec["threshold_cm"],
                    }
                )
        ds = Dataset.from_list(rows)
        return ds.cast_column("images", Sequence(HFImage()))

    ds_dict = DatasetDict(
        {
            "train": _to_hf_split("train"),
            "test": _to_hf_split("eval"),
            "shift_eval": _to_hf_split("shift_eval"),
        }
    )
    ds_dict.save_to_disk(str(HF_DATASET_DIR))

    if hub_dataset_id:
        ds_dict.push_to_hub(hub_dataset_id, private=True)

    volume.commit()
    return str(HF_DATASET_DIR)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    hub_model_id: str | None = None,
    max_steps: int = -1,
    seed: int = 42,
) -> int:
    """Run Halo SFT LoRA on 1x B200 using projects/linejudge/configs/sft-muse-glimmer-30b-linejudge-lora.yaml."""
    _ensure_dirs()
    os.chdir("/workspace")

    cmd = [
        "python3",
        "scripts/training/sft.py",
        str(CONFIG_PATH),
        f"--output_dir={CHECKPOINT_DIR}",
        f"--seed={seed}",
        "--report_to=none",
    ]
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
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_model(
    adapter: str | None = None,
    seeds: str = "42,43,44",
    tag: str = "baseline",
    temperature: float = 0.0,
) -> dict:
    """Evaluate base Muse-Glimmer-30B or a trained LoRA adapter on eval and shift_eval."""
    _ensure_dirs()
    os.chdir("/workspace")

    out_json = EVAL_DIR / f"{tag}.json"
    cmd = [
        "python3",
        "projects/linejudge/eval.py",
        "--data",
        str(DATA_DIR),
        "--split",
        "both",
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

    subprocess.run(cmd, check=True)
    volume.commit()
    return json.loads(out_json.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    stage: str = "prepare",
    hub_dataset_id: str = "",
    hub_model_id: str = "",
    adapter: str = "",
    seeds: str = "42,43,44",
    max_steps: int = -1,
    seed: int = 42,
) -> None:
    if stage == "prepare":
        path = prepare_dataset.remote(hub_dataset_id=hub_dataset_id or None)
        print(f"Prepared HF dataset at {path}")
    elif stage == "baseline":
        rep = eval_model.remote(adapter=None, seeds=seeds, tag="baseline")
        print(json.dumps(rep["splits"], indent=2))
    elif stage == "train":
        rc = train_sft.remote(
            hub_model_id=hub_model_id or None,
            max_steps=max_steps,
            seed=seed,
        )
        if rc != 0:
            raise SystemExit(rc)
    elif stage == "eval":
        adapter_path = adapter or str(CHECKPOINT_DIR)
        rep = eval_model.remote(adapter=adapter_path, seeds=seeds, tag="sft_lora")
        print(json.dumps(rep["splits"], indent=2))
    else:
        raise SystemExit(f"Unknown stage: {stage}. Use prepare | baseline | train | eval.")
