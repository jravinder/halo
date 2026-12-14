"""Small-model baseline for Line Judge: MobileNetV3-small (ImageNet init, ~1.5M params after the 3-class head).

Trains on the exact rows the 30B LoRA saw (/mnt/halo/datasets/linejudge_raw/train_mix25.jsonl on the
halo-linejudge-runs volume), scores eval / shift_eval / real_holdout with verifier.score_predictions.
One GPU per seed, seeds in parallel. Writes only under /mnt/halo/baseline_small/<tag>/.

  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/linejudge/baseline_small/modal_small.py --tag run1
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import modal

APP_NAME = "halo-linejudge-small-baseline"
VOLUME_NAME = "halo-linejudge-runs"
GPU = "L4"
HERE = Path(__file__).resolve().parent

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "pillow")
    .add_local_file(str(HERE.parent / "verifier.py"), remote_path="/root/verifier.py")
)

RAW = "/mnt/halo/datasets/linejudge_raw"
REAL = "/mnt/halo/datasets/linejudge_real"
CLASSES = ("IN", "OUT", "REVIEW")


def _load(path: str, base: str | None) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    for r in rows:
        if base is None:  # train_mix rows carry absolute /__modal/volumes/<id>/... paths
            r["_img"] = re.sub(r"^/__modal/volumes/[^/]+/", "/mnt/halo/", r["images"][0])
        else:
            r["_img"] = f"{base}/{r['image_path']}"
    return rows


@app.function(image=image, gpu=GPU, cpu=8.0, memory=32768, volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def train_seed(seed: int, tag: str, size: int = 640, max_epochs: int = 25, patience: int = 6) -> dict:
    import random
    import sys

    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    sys.path.insert(0, "/root")
    from verifier import score_predictions

    t_start = time.time()
    out_dir = Path(f"/mnt/halo/baseline_small/{tag}/seed{seed}")
    if out_dir.exists():
        raise RuntimeError(f"{out_dir} exists; refusing to overwrite")
    out_dir.mkdir(parents=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda")

    train_all = _load(f"{RAW}/train_mix25.jsonl", None)
    splits = {
        "eval": _load(f"{RAW}/eval.jsonl", RAW),
        "shift_eval": _load(f"{RAW}/shift_eval.jsonl", RAW),
        "real_holdout": _load(f"{REAL}/real_holdout.jsonl", REAL),
    }
    # 10% early-stopping split grouped by image file, so upsampled real duplicates never straddle it.
    files = sorted({r["_img"] for r in train_all})
    rng = random.Random(seed)
    rng.shuffle(files)
    val_files = set(files[: len(files) // 10])
    tr = [r for r in train_all if r["_img"] not in val_files]
    va = [r for r in train_all if r["_img"] in val_files]

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_train = T.Compose([
        T.Resize((size, size)),
        T.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        T.ColorJitter(0.15, 0.15, 0.1),
        T.ToTensor(), norm,
    ])
    tf_eval = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])

    class DS(Dataset):
        def __init__(self, rows, tf):
            self.rows, self.tf = rows, tf

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            return self.tf(Image.open(r["_img"]).convert("RGB")), CLASSES.index(r["ground_truth"])

    dl = lambda rows, tf, sh: DataLoader(DS(rows, tf), batch_size=32, shuffle=sh, num_workers=7, pin_memory=True,
                                         persistent_workers=True)
    train_dl = dl(tr, tf_train, True)

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 3)
    model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    crit = nn.CrossEntropyLoss()

    def predict(rows) -> list[str]:
        model.eval()
        calls = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _ in DataLoader(DS(rows, tf_eval), batch_size=64, num_workers=7):
                calls += model(x.to(dev, non_blocking=True)).argmax(1).tolist()
        # margin_cm is a placeholder: the classifier predicts only the call, so margin MAE is not meaningful.
        return [json.dumps({"call": CLASSES[c], "margin_cm": 0.0, "reason": "small classifier"}) for c in calls]

    best, best_ep, bad, history = -1e9, -1, 0, []
    ckpt = out_dir / "best.pt"
    for ep in range(max_epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        v = score_predictions(va, predict(va))["overall"]
        history.append({"epoch": ep, "train_loss": round(tot / n, 4), "val_reward": v["mean_reward"],
                        "val_bal_acc": v["balanced_accuracy"], "t": round(time.time() - t_start, 1)})
        print(seed, history[-1], flush=True)
        if v["mean_reward"] > best:
            best, best_ep, bad = v["mean_reward"], ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                break
    train_sec = time.time() - t_start
    model.load_state_dict(torch.load(ckpt))

    results = {}
    for name, rows in splits.items():
        preds = predict(rows)
        sc = score_predictions(rows, preds)
        results[name] = {"overall": sc["overall"], "per_sport": sc["per_sport"], "confusion": sc["confusion"],
                         "frame_outputs": [{"id": r["id"], "sport": r.get("sport"), "gt": r["ground_truth"],
                                            "call": json.loads(p)["call"]} for r, p in zip(rows, preds)]}

    # Latency: batch 1, fp32 and fp16 autocast, after warmup.
    model.eval()
    x = torch.randn(1, 3, size, size, device=dev)
    lat = {}
    with torch.no_grad():
        for label, amp in (("fp32", False), ("fp16", True)):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                for _ in range(20):
                    model(x)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(200):
                    model(x)
                torch.cuda.synchronize()
                lat[label] = round((time.perf_counter() - t0) / 200 * 1000, 3)

    rep = {
        "seed": seed, "gpu": torch.cuda.get_device_name(0), "modal_gpu": GPU, "input_px": size,
        "params": n_params, "train_rows": len(tr), "val_rows": len(va), "best_epoch": best_ep,
        "best_val_reward": best, "epochs_run": len(history), "history": history,
        "ms_per_frame_batch1": lat, "train_sec": round(train_sec, 1),
        "wall_sec": round(time.time() - t_start, 1), "splits": results,
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    volume.commit()
    return rep


@app.local_entrypoint()
def main(tag: str = "run1", size: int = 640, seeds: str = "42,43,44"):
    t0 = time.time()
    seed_list = [int(s) for s in seeds.split(",")]
    reps = list(train_seed.starmap([(s, tag, size) for s in seed_list]))
    out = HERE / f"raw_{tag}.json"
    out.write_text(json.dumps({"tag": tag, "client_wall_sec": round(time.time() - t0, 1), "reports": reps}, indent=2))
    for r in reps:
        print(r["seed"], r["gpu"], r["wall_sec"], {k: v["overall"]["mean_reward"] for k, v in r["splits"].items()})
    print("wrote", out)
