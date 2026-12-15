"""8-way dihedral TTA for trained fold models, with checks that each checkpoint is the expected one.

For every model (encoder, fold, best epoch, checkpoint, the validation probabilities saved by its training
run) this module:
  1. loads the checkpoint and checks its encoder, fold and epoch against the expected values;
  2. predicts the first `--check-tiles` validation tiles WITHOUT TTA and compares them with the probabilities
     the training run saved (same tiles, same order): a different checkpoint would not match;
  3. predicts all its validation tiles (the IDs of the saved file, so the fold is the training fold by
     construction) and the test tiles WITH TTA.
Outputs in --out: `<encoder>_fold<k>_val_tta.npz` per model and `<encoder>_test_tta.npz` (mean over that
encoder's models), float16 compressed, the same format as `--save-probs`.

CLI: python -m roadseg.tta --data-dir DIR --test-csv Test.csv --out OUT \
        --model resnet34:0:22:/path/best.pt:/path/val_probs.npz [--model ...]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import TileDataset
from .model import build_model
from .predict import load_probs, predict_probs, save_probs

CHECK_MEAN_ABS = 2e-3  # mean |p - saved p| allowed on the check tiles (AMP and batch-size noise only)


@dataclass
class ModelSpec:
    encoder: str
    fold: int
    epoch: int
    checkpoint: str
    saved_val: str

    @classmethod
    def parse(cls, text: str) -> "ModelSpec":
        encoder, fold, epoch, checkpoint, saved_val = text.split(":", 4)
        return cls(encoder, int(fold), int(epoch), checkpoint, saved_val)


def load_checked(spec: ModelSpec) -> tuple[torch.nn.Module, dict]:
    """Model from the checkpoint; raises if encoder, fold or epoch differ from the spec."""
    ck = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
    found = {
        "encoder": ck.get("encoder") or "resnet34",  # E04's checkpoint predates the field: resnet34
        "fold": ck.get("fold"),
        "epoch": ck.get("epoch"),
    }
    expected = {"encoder": spec.encoder, "fold": spec.fold, "epoch": spec.epoch}
    if found != expected:
        raise ValueError(f"{spec.checkpoint}: checkpoint is {found}, expected {expected}")
    model = build_model(
        pretrained=False,
        encoder=found["encoder"],
        vit_input=ck.get("vit_input") or 448,
        orientation_classes=ck.get("orientation_classes", 0),
        input_scale=ck.get("input_scale", 1),
        line_head=ck.get("line_head", False),
        line_mix=ck.get("line_mix", 0.5),
    )
    model.load_state_dict(ck["model"])
    return model, found


def _probs(model, data_dir, ids, mpps, device, tta, batch_size, workers) -> np.ndarray:
    loader = DataLoader(
        TileDataset(data_dir, list(ids), mpps, labels=None),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.startswith("cuda"),
    )
    out = [p for _, _, p in predict_probs(model, loader, device, tta=tta)]
    return np.concatenate(out) if out else np.zeros((0, 256, 256), np.float16)


def check_against_saved(model, data_dir, saved_ids, mpps, saved_probs, n, device, batch_size, workers) -> dict:
    """Mean and max |p - saved p| without TTA on the first n saved validation tiles."""
    n = min(n, len(saved_ids))
    p = _probs(model, data_dir, saved_ids[:n], mpps, device, False, batch_size, workers).astype(np.float32)
    diff = np.abs(p - saved_probs[:n].astype(np.float32))
    return {"tiles": n, "mean_abs": float(diff.mean()), "max_abs": float(diff.max())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True, help="encoder:fold:epoch:checkpoint:saved_val_probs")
    ap.add_argument("--check-tiles", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-tta", action="store_true", help="tests only: plain prediction")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tta = not a.no_tta
    os.makedirs(a.out, exist_ok=True)
    specs = [ModelSpec.parse(m) for m in a.model]
    test = pd.read_csv(a.test_csv, dtype={"metres_per_pixel": str})
    test_ids = test["ID"].tolist()
    test_mpps = dict(zip(test["ID"], test["metres_per_pixel"].astype(float)))
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    report = []
    for spec in specs:
        t0 = time.time()
        model, found = load_checked(spec)
        model.to(device)
        val_ids, val_mpp_list, saved = load_probs(spec.saved_val)
        val_mpps = dict(zip(val_ids, val_mpp_list))
        check = check_against_saved(
            model, a.data_dir, val_ids, val_mpps, saved, a.check_tiles, device, a.batch_size, a.workers
        )
        print(
            f"CHECKPOINT {spec.encoder} fold {spec.fold}: {found} | {spec.checkpoint} | "
            f"{len(val_ids)} val tiles | check vs saved {check}",
            flush=True,
        )
        if check["mean_abs"] > CHECK_MEAN_ABS:
            raise ValueError(f"{spec.checkpoint} does not reproduce {spec.saved_val}: {check}")
        del saved
        val = _probs(model, a.data_dir, val_ids, val_mpps, device, tta, a.batch_size, a.workers)
        save_probs(os.path.join(a.out, f"{spec.encoder}_fold{spec.fold}_val_tta.npz"), val_ids, val_mpp_list, list(val))
        del val
        p_test = _probs(model, a.data_dir, test_ids, test_mpps, device, tta, a.batch_size, a.workers)
        if spec.encoder not in sums:
            sums[spec.encoder] = np.zeros(p_test.shape, np.float32)
            counts[spec.encoder] = 0
        for start in range(0, len(p_test), 256):
            sums[spec.encoder][start : start + 256] += p_test[start : start + 256].astype(np.float32)
        counts[spec.encoder] += 1
        del p_test, model
        if device == "cuda":
            torch.cuda.empty_cache()
        report.append(
            {"encoder": spec.encoder, "fold": spec.fold, "epoch": spec.epoch, **check, "seconds": time.time() - t0}
        )
        print(f"MODEL DONE {spec.encoder} fold {spec.fold} in {time.time() - t0:.0f} s", flush=True)
    for enc, acc in sums.items():
        acc /= counts[enc]
        save_probs(os.path.join(a.out, f"{enc}_test_tta.npz"), test_ids, [test_mpps[i] for i in test_ids], list(acc))
        print(f"wrote {enc}_test_tta.npz: mean of {counts[enc]} models", flush=True)
    with open(os.path.join(a.out, "tta_report.json"), "w") as f:
        json.dump({"tta": tta, "models": report}, f, indent=1)


if __name__ == "__main__":
    main()
