"""Training: U-Net ResNet-34, BCE+Dice on 5 px bands, city-weighted sampling and D6 augmentations.

The checkpoint is selected and the threshold chosen on the validation fold (weighted to the test
city mix) with buffered F1 at 1 m (default) or the APPROXIMATE combined score
(--select-by combined), never with mask F1.

CLI (Kaggle): python -m roadseg.train --data-dir /kaggle/working/zindi --train-csv .../Train.csv
              --mosaic-csv .../train_mosaic.csv --fold 0 --epochs 30 --out /kaggle/working/run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import CITY_SAMPLING_WEIGHT, SEED
from .cv import load_folds, split
from .dataset import MixedBatchSampler, TileDataset, city_sampler
from .geometry import ORIENT_IGNORE
from .model import ENCODERS, BceDiceLoss, build_model
from .predict import SELECT_KEYS, load_truths, predict_probs, save_probs, search_threshold, truths_for


TEST_TILES = 4548
VECTORIZE_S_PER_TILE = 0.005  # measured 4.5 ms/tile on Kaggle (roadseg.bench, 6 Dec)
# Thresholds searched during training (Pablo, 7 Dec): enough to pick the checkpoint, F1 only. The full grid
# from 0.01 (predict.DEFAULT_THRESHOLDS) is for scripts/tune_offline.py on saved probabilities: low
# thresholds on an early, noisy model make huge skeletons (ResNet fold 1, epoch 2: 1043 s validation).
TRAIN_THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)


def eval_epoch_list(epochs: int, eval_every: int, first_eval: int) -> list[int]:
    """Epochs that validate: every `eval_every`, none before `first_eval`, always the last one.

    first_eval defaults to 4 (Pablo, 9 Dec): the first validation, at epoch 2, took 923-1,433 s in E09/E11 (vs ~50-60 s
    later), enough to push the epoch-4 guard projection over its limit.
    """
    return [e for e in range(1, epochs + 1) if (e % eval_every == 0 and e >= first_eval) or e == epochs]


def project_run(history: list[dict], epochs: int, eval_epochs: list[int], elapsed_s: float, n_val: int) -> dict:
    """Projected total run time (seconds per part) from the epochs done so far.

    Training: median of the per-epoch training times so far (epoch 1 is atypically slow).
    Validation: the LAST measured validation (early validations are slower, the model is still noisy).
    Final: validation + test probabilities at the last validation's prediction speed, plus vectorising.
    """
    done = history[-1]["epoch"]
    train_s = float(np.median([r["train_seconds"] for r in history]))
    last_val = next(r for r in reversed(history) if r.get("val_seconds"))
    per_tile = last_val.get("val_predict_seconds", 0.0) / max(n_val, 1)
    parts = {
        "elapsed": elapsed_s,
        "train": (epochs - done) * train_s,
        "val": sum(1 for e in eval_epochs if e > done) * last_val["val_seconds"],
        "final": (n_val + TEST_TILES) * per_tile + TEST_TILES * VECTORIZE_S_PER_TILE,
    }
    return {
        "parts": parts,
        "hours": sum(parts.values()) / 3600,
        "train_s": train_s,
        "val_s": last_val["val_seconds"],
        "left_epochs": epochs - done,
        "left_evals": sum(1 for e in eval_epochs if e > done),
    }


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_init(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def orientation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """E09: cross-entropy on road pixels only (target ORIENT_IGNORE elsewhere); 0 if a batch has no road."""
    if not bool((target != ORIENT_IGNORE).any()):
        return logits.sum() * 0.0  # keeps the graph (and AMP scaler) happy without a NaN mean
    return F.cross_entropy(logits.float(), target, ignore_index=ORIENT_IGNORE)


def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_fn,
    device,
    scaler=None,
    scheduler=None,
    log_every: int = 0,
    epoch: int = 0,
    orientation_weight: float = 0.0,
    line_weight: float = 0.0,
) -> float:
    """One pass over `loader`; with log_every > 0, print loss and seconds per iteration every N batches.

    orientation_weight > 0 (E09): total loss = mask loss + weight x orientation cross-entropy.
    line_weight > 0 (E14): total loss = mask loss + weight x BCE of the line head against the soft centre line.
    """
    model.train()
    total, n = 0.0, 0
    t_start = t_win = time.time()
    n_batches = len(loader)
    for it, batch in enumerate(loader, 1):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=scaler is not None):
            if line_weight:
                band_logits, line_logits = model(x, with_line=True)
                line = batch["line"].to(device, non_blocking=True)
                loss = loss_fn(band_logits, y) + line_weight * F.binary_cross_entropy_with_logits(
                    line_logits.float(), line
                )
            elif orientation_weight:
                mask_logits, orient_logits = model(x, with_orientation=True)
                orient = batch["orient"].to(device, non_blocking=True)
                loss = loss_fn(mask_logits, y) + orientation_weight * orientation_loss(orient_logits, orient)
            else:
                loss = loss_fn(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * len(x)
        n += len(x)
        if log_every and (it % log_every == 0 or it == n_batches):
            now = time.time()
            done = it % log_every or log_every
            print(
                f"  epoch {epoch} it {it}/{n_batches} loss {total / max(n, 1):.4f} | "
                f"{(now - t_win) / done:.3f} s/it | {now - t_start:.0f}s elapsed",
                flush=True,
            )
            t_win = now
    return total / max(n, 1)


def evaluate(
    model,
    loader,
    device,
    labels,
    workers: int = 0,
    tta: bool = False,
    select_by: str = "f1",
    report_topology: bool = False,
    timings: dict | None = None,
    thresholds=TRAIN_THRESHOLDS,
) -> tuple[dict, list[dict]]:
    """Validation probabilities (GPU) then threshold search (CPU); `timings` gets both durations."""
    t0 = time.time()
    ids, mpps, probs = [], [], []
    for b_ids, b_mpps, p in predict_probs(model, loader, device, tta=tta):
        ids += b_ids
        mpps += b_mpps
        probs += list(p)
    if timings is not None:
        timings["val_predict_seconds"] = time.time() - t0
        t0 = time.time()
    out = search_threshold(
        probs,
        truths_for(ids, labels),
        mpps,
        thresholds=thresholds,
        workers=workers,
        select_by=select_by,
        report_topology=report_topology,
    )
    if timings is not None:
        timings["val_search_seconds"] = time.time() - t0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder with images/<ID>.png")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--mosaic-csv", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument(
        "--first-eval-epoch",
        type=int,
        default=4,
        help="no validation before this epoch (the last epoch always validates); 1 = old behaviour",
    )
    ap.add_argument("--weights-path", default=None, help="local pretrained encoder weights")
    ap.add_argument(
        "--encoder",
        choices=ENCODERS,
        default="resnet34",
        help="dinov2_vits14 (D7): only once DINOv2 is declared on the forum",
    )
    ap.add_argument(
        "--vit-input",
        type=int,
        default=448,
        help="dinov2 only: tile resized to this (multiple of 14; 448 -> 8 px/token, 336 -> 10.7)",
    )
    ap.add_argument(
        "--input-scale",
        type=int,
        default=1,
        help="E11, U-Net encoders: tile enlarged x N (bilinear) before the network, logits back to 256",
    )
    ap.add_argument(
        "--encoder-lr-mult",
        type=float,
        default=1.0,
        help="encoder learning rate = lr * this (e.g. 0.1 for a ViT); 1.0 = one group",
    )
    ap.add_argument(
        "--save-val-probs",
        default=None,
        help="after training, write the best checkpoint's validation probabilities (.npz)",
    )
    ap.add_argument(
        "--select-by",
        choices=sorted(SELECT_KEYS),
        default="f1",
        help="checkpoint/threshold criterion: buffered F1 or APPROXIMATE combined score",
    )
    ap.add_argument(
        "--topology-report",
        action="store_true",
        help="also report approximate APLS/TOPO at the chosen threshold (default: F1 only)",
    )
    ap.add_argument(
        "--no-topology-report", action="store_true", help="kept for old notebooks: F1 only is now the default"
    )
    ap.add_argument("--limit-train", type=int, default=0, help="debug: use only N training tiles")
    ap.add_argument("--limit-val", type=int, default=0, help="debug: use only N validation tiles")
    ap.add_argument("--log-every", type=int, default=50, help="print progress every N batches (0 = off)")
    ap.add_argument(
        "--max-hours",
        type=float,
        default=0.0,
        help="at the guard epoch, stop if the projected run time exceeds this many hours (0 = off)",
    )
    ap.add_argument(
        "--guard-epoch",
        type=int,
        default=4,
        help="project at the first validated epoch >= this (early epochs are atypically slow)",
    )
    ap.add_argument(
        "--orientation-weight",
        type=float,
        default=0.0,
        help="E09: weight of the road-orientation cross-entropy (second decoder head); 0 = off",
    )
    ap.add_argument(
        "--orientation-classes", type=int, default=36, help="E09: orientation bins over 0-180 degrees (36 -> 5 degrees)"
    )
    ap.add_argument(
        "--line-weight",
        type=float,
        default=0.0,
        help="E14: weight of the soft centre-line head (second output); 0 = off",
    )
    ap.add_argument("--line-sigma", type=float, default=1.0, help="E14: Gaussian sigma (px) of the centre-line target")
    ap.add_argument(
        "--line-mix", type=float, default=0.5, help="E14: inference map = mix x band + (1 - mix) x line probabilities"
    )
    ap.add_argument("--no-city-weights", action="store_true", help="E15: uniform sampling (D6 city weights off)")
    ap.add_argument("--extra-data-dir", default=None, help="E10: folder with images/<ID>.png of external tiles")
    ap.add_argument("--extra-csv", default=None, help="E10: external tiles (ID, geometry, metres_per_pixel)")
    ap.add_argument(
        "--extra-per-batch",
        type=int,
        default=0,
        help="E10: external tiles in every training batch (same batches per epoch as without)",
    )
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="run")
    a = ap.parse_args(argv)

    seed_everything(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels, mpps = load_truths(a.train_csv)
    folds = load_folds(a.mosaic_csv)
    train_ids, val_ids = split(folds, a.fold)
    if a.limit_train:
        train_ids = train_ids[: a.limit_train]
    if a.limit_val:
        val_ids = val_ids[: a.limit_val]
    key = SELECT_KEYS[a.select_by]
    print(
        f"device {device} | fold {a.fold}: {len(train_ids)} train, {len(val_ids)} val tiles | select by {key}",
        flush=True,
    )

    n_orient = a.orientation_classes if a.orientation_weight else 0
    if a.line_weight and n_orient:
        raise SystemExit("--line-weight and --orientation-weight cannot be combined")
    city_w = None if a.no_city_weights else CITY_SAMPLING_WEIGHT
    print(
        f"city sampling weights: {city_w or 'uniform (D6 off)'} | line head: "
        f"{f'weight {a.line_weight}, sigma {a.line_sigma}, mix {a.line_mix}' if a.line_weight else 'off'}",
        flush=True,
    )
    train_ds = TileDataset(
        a.data_dir,
        train_ids,
        mpps,
        labels,
        augment=True,
        orientation_classes=n_orient,
        line_sigma=a.line_sigma if a.line_weight else 0.0,
    )
    val_ds = TileDataset(a.data_dir, val_ids, mpps, labels, augment=False)
    g = torch.Generator().manual_seed(a.seed)
    if a.extra_per_batch:
        import pandas as pd
        from torch.utils.data import ConcatDataset

        extra = pd.read_csv(a.extra_csv)
        extra_ds = TileDataset(
            a.extra_data_dir,
            extra["ID"].tolist(),
            dict(zip(extra["ID"], extra["metres_per_pixel"])),
            dict(zip(extra["ID"], extra["geometry"])),
            augment=True,
        )
        num_batches = len(train_ids) // a.batch_size  # as without extras: same iterations per epoch
        main = city_sampler(
            train_ids, mpps, num_samples=num_batches * (a.batch_size - a.extra_per_batch), weights=city_w, seed=a.seed
        )
        batches = MixedBatchSampler(
            main, len(train_ds), len(extra_ds), a.batch_size, a.extra_per_batch, num_batches, seed=a.seed
        )
        print(
            f"extra tiles: {len(extra_ds)} from {a.extra_csv} | {a.extra_per_batch} of {a.batch_size} per batch, "
            f"{num_batches} batches per epoch",
            flush=True,
        )
        train_loader = DataLoader(
            ConcatDataset([train_ds, extra_ds]),
            batch_sampler=batches,
            num_workers=a.workers,
            pin_memory=device == "cuda",
            worker_init_fn=_worker_init,
            generator=g,
            persistent_workers=a.workers > 0,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=a.batch_size,
            sampler=city_sampler(train_ids, mpps, weights=city_w, seed=a.seed),
            num_workers=a.workers,
            pin_memory=device == "cuda",
            drop_last=True,
            worker_init_fn=_worker_init,
            generator=g,
            persistent_workers=a.workers > 0,
        )
    val_loader = DataLoader(val_ds, batch_size=a.batch_size * 2, shuffle=False, num_workers=a.workers)

    model = build_model(
        pretrained=True,
        weights_path=a.weights_path,
        encoder=a.encoder,
        vit_input=a.vit_input,
        orientation_classes=n_orient,
        input_scale=a.input_scale,
        line_head=bool(a.line_weight),
        line_mix=a.line_mix,
    ).to(device)
    if a.encoder_lr_mult == 1.0:
        groups, max_lr = [{"params": list(model.parameters())}], a.lr
    else:
        enc = {id(p) for p in model.encoder.parameters()}
        groups = [
            {"params": [p for p in model.parameters() if id(p) in enc]},
            {"params": [p for p in model.parameters() if id(p) not in enc]},
        ]
        max_lr = [a.lr * a.encoder_lr_mult, a.lr]
    optimizer = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=a.epochs, steps_per_epoch=len(train_loader), pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    loss_fn = BceDiceLoss()

    best, history = None, []
    eval_epochs = eval_epoch_list(a.epochs, a.eval_every, a.first_eval_epoch)
    guard_epoch = next((e for e in eval_epochs if e >= a.guard_epoch), a.epochs)
    t_run = time.time()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            scaler,
            scheduler,
            log_every=a.log_every,
            epoch=epoch,
            orientation_weight=a.orientation_weight,
            line_weight=a.line_weight,
        )
        rec = {
            "epoch": epoch,
            "train_loss": loss,
            "seconds": None,
            "train_seconds": time.time() - t0,
            "val_seconds": 0.0,
        }
        if epoch in eval_epochs:
            t_val = time.time()
            timings: dict = {}
            top, grid = evaluate(
                model,
                val_loader,
                device,
                labels,
                workers=a.workers,
                select_by=a.select_by,
                report_topology=a.topology_report and not a.no_topology_report,
                timings=timings,
            )
            rec.update(val=top, grid=grid, val_seconds=time.time() - t_val, **timings)
            if best is None or top[key] > best[key]:
                best = {**top, "epoch": epoch}
                torch.save(
                    {
                        "model": model.state_dict(),
                        "threshold": top["threshold"],
                        "encoder": a.encoder,
                        "vit_input": a.vit_input,
                        "orientation_classes": n_orient,
                        "input_scale": a.input_scale,
                        "line_head": bool(a.line_weight),
                        "line_mix": a.line_mix,
                        "select_by": a.select_by,
                        "epoch": epoch,
                        "fold": a.fold,
                        "seed": a.seed,
                    },
                    os.path.join(a.out, "best.pt"),
                )
        rec["seconds"] = time.time() - t0
        history.append(rec)
        val_txt = (
            ""
            if "val" not in rec
            else (
                f" | val F1 {rec['val']['f1']:.4f} mix {rec['val']['f1_test_mix']:.4f} "
                f"thr {rec['val']['threshold']:.2f} "
                + " ".join(f"{k[:3]} {v:.3f}" for k, v in rec["val"]["f1_by_city"].items())
                + (
                    ""
                    if "combined_test_mix" not in rec["val"]
                    else f" | approx APLS {rec['val']['apls_approx']:.3f} TOPO {rec['val']['topo_approx']:.3f} "
                    f"combined mix {rec['val']['combined_test_mix']:.4f}"
                )
            )
        )
        print(
            f"epoch {epoch:3d} loss {loss:.4f}{val_txt} ({rec['seconds']:.0f}s: train "
            f"{rec['train_seconds']:.0f}s + val {rec['val_seconds']:.0f}s)",
            flush=True,
        )
        with open(os.path.join(a.out, "history.json"), "w") as f:
            json.dump({"args": vars(a), "best": best, "history": history}, f, indent=1)
        if epoch == guard_epoch:
            # Project from the epochs done: median training time and the LAST validation (project_run).
            pr = project_run(history, a.epochs, eval_epochs, time.time() - t_run, len(val_ids))
            parts = pr["parts"]
            print(
                f"PROJECTION after epoch {epoch}: {a.epochs} epochs ~ {pr['hours']:.2f} h = elapsed "
                f"{parts['elapsed'] / 3600:.2f} h + {pr['left_epochs']} x train {pr['train_s']:.0f}s median "
                f"({parts['train'] / 3600:.2f} h) + {pr['left_evals']} x val {pr['val_s']:.0f}s last "
                f"({parts['val'] / 3600:.2f} h) + final prediction ~{parts['final'] / 60:.0f} min (setup before "
                f"training not included){f' | limit {a.max_hours:.2f} h' if a.max_hours else ''}",
                flush=True,
            )
            if a.max_hours and pr["hours"] > a.max_hours:
                raise SystemExit(
                    f"STOPPED: projected {pr['hours']:.2f} h > --max-hours {a.max_hours:.2f}. "
                    f"Reduce epochs or input size and relaunch."
                )
    torch.save(
        {
            "model": model.state_dict(),
            "threshold": best["threshold"] if best else 0.5,
            "encoder": a.encoder,
            "vit_input": a.vit_input,
            "orientation_classes": n_orient,
            "input_scale": a.input_scale,
            "line_head": bool(a.line_weight),
            "line_mix": a.line_mix,
            "select_by": a.select_by,
            "epoch": a.epochs,
            "fold": a.fold,
            "seed": a.seed,
        },
        os.path.join(a.out, "last.pt"),
    )
    print("best", json.dumps(best))
    if a.save_val_probs and best is not None:
        ckpt = torch.load(os.path.join(a.out, "best.pt"), map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        ids, tile_mpps, probs = [], [], []
        for b_ids, b_mpps, p in predict_probs(model, val_loader, device):
            ids += b_ids
            tile_mpps += b_mpps
            probs += list(p)
        save_probs(a.save_val_probs, ids, tile_mpps, probs)
        print(f"Wrote {a.save_val_probs}: {len(ids)} validation tiles (best epoch {ckpt['epoch']})")
        if a.line_weight:  # E14: also each head alone, to choose the mix offline
            for name, mix in (("band", 1.0), ("line", 0.0)):
                model.mix = mix
                out = a.save_val_probs.replace(".npz", f"_{name}.npz")
                ids2, m2, p2 = [], [], []
                for b_ids, b_mpps, p in predict_probs(model, val_loader, device):
                    ids2 += b_ids
                    m2 += b_mpps
                    p2 += list(p)
                save_probs(out, ids2, m2, p2)
                print(f"Wrote {out} (mix {mix})")
            model.mix = a.line_mix


if __name__ == "__main__":
    main()
