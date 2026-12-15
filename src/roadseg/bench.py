"""Timing benchmark (Kaggle GPU) to size a run before launching it.

For each model configuration: seconds per training iteration (real DataLoader with augmentation and
city sampling, AMP, AdamW, BCE+Dice) after a warm-up, validation inference seconds per tile and peak
GPU memory. Models are built WITHOUT pretrained weights: same compute, nothing to download or disclose.
Separately, the CPU cost of one validation threshold search (current grid, approximate APLS/TOPO at the
chosen threshold) on saved validation probabilities, which does not depend on the encoder.

CLI: python -m roadseg.bench --data-dir DIR --train-csv Train.csv --mosaic-csv train_mosaic.csv
     --val-probs val_probs.npz [--configs resnet34_256,dinov2_448,dinov2_336,convnext_small_256]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
from torch.utils.data import DataLoader

from .cv import load_folds, split
from .dataset import TileDataset, city_sampler
from .model import BceDiceLoss, build_model
from .predict import load_probs, load_truths, predict_probs, search_threshold, truths_for
from .train import TRAIN_THRESHOLDS, _worker_init, seed_everything

CONFIGS = {
    "resnet34_256": {"encoder": "resnet34"},
    "dinov2_448": {"encoder": "dinov2_vits14", "vit_input": 448},
    "dinov2_336": {"encoder": "dinov2_vits14", "vit_input": 336},
    "convnext_small_256": {"encoder": "convnext_small"},
    # Architecture only, NEVER pretrained (Pablo, 7 Dec): DINOv3 weights are not approved (D7), so nothing
    # is downloaded; the compute is the same as with weights. Same decoder as our DINOv2 model.
    "dinov3_vitl16_256": {"arch": "dinov3_vitl16", "vit_input": 256},
    "dinov3_vitl16_448": {"arch": "dinov3_vitl16", "vit_input": 448},
    # Larger DINOv2 (Pablo, 10 Dec), timing only: timm architectures without a pretrained tag, so nothing is
    # downloaded; weights `.lvd142m` (Apache-2.0, not gated) only for a real run. 4 blocks at the same relative
    # depths as ViT-S (2, 5, 8, 11).
    "dinov2b_448": {"timm_arch": "vit_base_patch14_dinov2", "layers": (2, 5, 8, 11), "vit_input": 448},
    "dinov2b_336": {"timm_arch": "vit_base_patch14_dinov2", "layers": (2, 5, 8, 11), "vit_input": 336},
    "dinov2l_448": {"timm_arch": "vit_large_patch14_dinov2", "layers": (5, 11, 17, 23), "vit_input": 448},
    "dinov2l_336": {"timm_arch": "vit_large_patch14_dinov2", "layers": (5, 11, 17, 23), "vit_input": 336},
}
DINOV3_ARCH = "vit_large_patch16_dinov3"  # timm architecture name: no pretrained tag, no weights
DINOV3_LAYERS = (5, 11, 17, 23)  # 24 blocks: the same relative depths as DINOv2-S (2, 5, 8, 11)


def bench_model(cfg: dict) -> torch.nn.Module:
    """Model for timing only, always WITHOUT pretrained weights."""
    if cfg.get("arch") == "dinov3_vitl16":
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"  # belt and braces: no download can happen
        from .model import DinoV2Seg

        return DinoV2Seg(
            pretrained=False, input_size=cfg["vit_input"], timm_name=DINOV3_ARCH, layers=DINOV3_LAYERS, patch=16
        )
    if "timm_arch" in cfg:
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        from .model import DinoV2Seg

        return DinoV2Seg(
            pretrained=False,
            input_size=cfg["vit_input"],
            timm_name=cfg["timm_arch"],
            layers=tuple(cfg["layers"]),
            patch=14,
        )
    return build_model(pretrained=False, **cfg)


TEST_TILES = 4548
SETUP_SECONDS = 300  # pip, data symlinks, image pre-read (61 s on E06), weights download: estimate


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def bench_train(cfg: dict, data_dir, ids, mpps, labels, iters, warmup, batch_size, workers, device) -> dict:
    seed_everything(42)
    ds = TileDataset(data_dir, ids, mpps, labels, augment=True)
    sampler = city_sampler(ids, mpps, num_samples=(iters + warmup) * batch_size, seed=42)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=device.startswith("cuda"),
        drop_last=True,
        worker_init_fn=_worker_init,
    )
    model = bench_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda") if device.startswith("cuda") else None
    loss_fn = BceDiceLoss()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t0 = None
    for it, batch in enumerate(loader):
        if it == warmup:
            _sync(device)
            t0 = time.time()
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=scaler is not None):
            loss = loss_fn(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
    _sync(device)
    s_it = (time.time() - t0) / iters
    mem = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else float("nan")
    return {
        "model": model,
        "train_s_per_it": s_it,
        "peak_mem_gib": mem,
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
    }


def bench_infer(model, data_dir, ids, mpps, batch_size, workers, device) -> float:
    ds = TileDataset(data_dir, ids, mpps, labels=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    next(
        iter(
            predict_probs(
                model,
                DataLoader(TileDataset(data_dir, ids[:batch_size], mpps, labels=None), batch_size=batch_size),
                device,
            )
        )
    )  # warm-up
    _sync(device)
    t0 = time.time()
    n = sum(len(b_ids) for b_ids, _, _ in predict_probs(model, loader, device))
    _sync(device)
    return (time.time() - t0) / n


def bench_val_search(val_probs: str, train_csv: str, workers: int) -> dict:
    """CPU seconds of one validation as in training now (TRAIN_THRESHOLDS, F1 only) and of one vectorisation."""
    from .predict import vectorize_many

    ids, mpps, probs = load_probs(val_probs)
    labels, _ = load_truths(train_csv)
    probs = list(probs)
    t0 = time.time()
    best, _ = search_threshold(
        probs, truths_for(ids, labels), mpps, thresholds=TRAIN_THRESHOLDS, workers=workers, report_topology=False
    )
    search_s = time.time() - t0
    t0 = time.time()
    vectorize_many(probs, best["threshold"], workers, mpps)
    vec_s = time.time() - t0
    return {
        "val_tiles": len(ids),
        "thresholds": len(TRAIN_THRESHOLDS),
        "val_search_s": search_s,
        "vectorize_s_per_tile": vec_s / len(ids),
    }


def project(r: dict, cpu: dict, n_train: int, n_val: int, batch_size: int, budget_h: float) -> dict:
    """Seconds per epoch and how many epochs fit in `budget_h` (validation every epoch or every 2)."""
    train_epoch = (n_train // batch_size) * r["train_s_per_it"]
    val_epoch = n_val * r["infer_s_per_tile"] + cpu["val_search_s"] * n_val / cpu["val_tiles"]
    final = (n_val + TEST_TILES) * r["infer_s_per_tile"] + (n_val + TEST_TILES) * cpu[
        "vectorize_s_per_tile"
    ]  # val_probs + test prediction
    avail = budget_h * 3600 - SETUP_SECONDS - final
    return {
        "train_epoch_s": train_epoch,
        "val_epoch_s": val_epoch,
        "epoch_s": train_epoch + val_epoch,
        "final_s": final,
        "max_epochs_eval_every_1": max(0, math.floor(avail / (train_epoch + val_epoch))),
        "max_epochs_eval_every_2": max(0, math.floor(avail / (train_epoch + val_epoch / 2))),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--mosaic-csv", required=True)
    ap.add_argument("--val-probs", required=True, help="saved validation probabilities (E04) for the CPU cost")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--infer-tiles", type=int, default=320)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--budget-hours", type=float, default=5.0)
    ap.add_argument("--out", default="bench.json")
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels, mpps = load_truths(a.train_csv)
    train_ids, val_ids = split(load_folds(a.mosaic_csv), a.fold)
    print(
        f"device {device} {torch.cuda.get_device_name(0) if device == 'cuda' else ''} | "
        f"{len(train_ids)} train, {len(val_ids)} val tiles",
        flush=True,
    )
    cpu = bench_val_search(a.val_probs, a.train_csv, a.workers)
    print(
        "CPU validation:",
        json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in cpu.items()}),
        flush=True,
    )
    results = {}
    for name in a.configs.split(","):
        cfg = CONFIGS[name]
        r = {}
        # Large models may not fit at the training batch size: halve it until they do (recorded).
        for bs in (a.batch_size, a.batch_size // 2, a.batch_size // 4):
            if bs < 1:
                break
            try:
                r = bench_train(cfg, a.data_dir, train_ids, mpps, labels, a.iters, a.warmup, bs, a.workers, device)
                model = r.pop("model")
                r["infer_s_per_tile"] = bench_infer(
                    model, a.data_dir, val_ids[: a.infer_tiles], mpps, bs * 2, a.workers, device
                )
                del model
                r["batch_size"] = bs
                r.update(project(r, cpu, len(train_ids), len(val_ids), bs, a.budget_hours))
                break
            except torch.cuda.OutOfMemoryError as e:
                r = {"error": f"OOM at batch {bs}: {e}"[:200]}
                model = None  # noqa: F841 - drops the last reference, so empty_cache() can free the GPU memory
                if device == "cuda":
                    torch.cuda.empty_cache()
        if device == "cuda":
            torch.cuda.empty_cache()
        results[name] = r
        print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    with open(a.out, "w") as f:
        json.dump({"cpu": cpu, "configs": results, "args": vars(a)}, f, indent=1)
    print(
        "\nconfig               batch s/it   train/ep  val/ep  epoch   mem GiB  epochs<=%.1fh (eval 1 / 2)"
        % a.budget_hours
    )
    for name, r in results.items():
        if "error" in r:
            print(f"{name:20s} {r['error']}")
            continue
        print(
            f"{name:20s} {r['batch_size']:5d} {r['train_s_per_it']:.3f}  {r['train_epoch_s']:7.0f}s {r['val_epoch_s']:6.0f}s "
            f"{r['epoch_s']:6.0f}s  {r['peak_mem_gib']:6.2f}   {r['max_epochs_eval_every_1']} / "
            f"{r['max_epochs_eval_every_2']}"
        )


if __name__ == "__main__":
    main()
