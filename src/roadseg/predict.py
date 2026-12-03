"""Inference: probabilities (optional 8-way dihedral TTA), vectorisation, threshold search.

CLI (Kaggle): python -m roadseg.predict --data-dir DIR --test-csv Test.csv --checkpoint best.pt
              --out submission.csv [--tta]
The threshold is read from the checkpoint (chosen on validation with buffered F1, never mask F1).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import city_of
from .dataset import TileDataset
from .geometry import parse_wkt
from .metric import LengthCounts, tile_counts, weighted_total
from .model import build_model
from .submission import write_submission
from .vectorize import vectorize

DEFAULT_THRESHOLDS = tuple(np.round(np.arange(0.20, 0.81, 0.05), 2))


@torch.no_grad()
def predict_probs(model: torch.nn.Module, loader: DataLoader, device: str, tta: bool = False):
    """Yield (ids, mpps, probs (B, H, W) float16 numpy) batch by batch."""
    model.eval()
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
            if not tta:
                p = torch.sigmoid(model(x).float())
            else:
                p = torch.zeros_like(x[:, :1])
                for k in range(8):
                    xt = torch.rot90(x, k % 4, dims=(2, 3))
                    if k >= 4:
                        xt = torch.flip(xt, dims=(3,))
                    pt = torch.sigmoid(model(xt).float())
                    if k >= 4:
                        pt = torch.flip(pt, dims=(3,))
                    p += torch.rot90(pt, -(k % 4), dims=(2, 3))
                p /= 8
        yield list(batch["id"]), batch["mpp"].tolist(), p[:, 0].cpu().numpy().astype(np.float16)


def _vectorize_prob(args):
    prob, threshold = args
    prob = prob.astype(np.float32)
    return vectorize(prob >= threshold, field=prob)


def vectorize_many(probs: list[np.ndarray], threshold: float, workers: int = 0) -> list:
    jobs = [(p, threshold) for p in probs]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_vectorize_prob, jobs, chunksize=8))
    return [_vectorize_prob(j) for j in jobs]


def score_threshold(probs, truths, mpps, threshold: float, workers: int = 0) -> dict:
    """Buffered F1 overall, per city and weighted to the test mix, for one threshold."""
    preds = vectorize_many(probs, threshold, workers)
    per_city: dict[str, LengthCounts] = {}
    total = LengthCounts()
    for p, t, m in zip(preds, truths, mpps):
        c = tile_counts(p, t, m)
        total += c
        per_city.setdefault(city_of(m), LengthCounts())
        per_city[city_of(m)] += c
    city_f1 = {k: v.f1 for k, v in per_city.items()}
    return {"threshold": float(threshold), "f1": total.f1, "precision": total.precision,
            "recall": total.recall, "f1_by_city": city_f1, "f1_test_mix": weighted_total(city_f1)}


def search_threshold(probs, truths, mpps, thresholds=DEFAULT_THRESHOLDS, workers: int = 0,
                     key: str = "f1_test_mix") -> tuple[dict, list[dict]]:
    """Pick the threshold that maximises buffered F1 (weighted to the test city mix by default)."""
    rows = [score_threshold(probs, truths, mpps, t, workers) for t in thresholds]
    return max(rows, key=lambda r: r[key]), rows


def load_truths(train_csv: str) -> tuple[dict[str, str], dict[str, float]]:
    """Train.csv -> (ID -> WKT, ID -> metres_per_pixel)."""
    df = pd.read_csv(train_csv, dtype={"metres_per_pixel": str})
    return dict(zip(df["ID"], df["geometry"])), dict(zip(df["ID"], df["metres_per_pixel"].astype(float)))


def truths_for(ids, labels: dict[str, str]):
    return [parse_wkt(labels[i]) for i in ids]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--threshold", type=float, default=None, help="override the checkpoint threshold")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    threshold = a.threshold if a.threshold is not None else ckpt["threshold"]

    test = pd.read_csv(a.test_csv, dtype={"metres_per_pixel": str})
    mpps = dict(zip(test["ID"], test["metres_per_pixel"].astype(float)))
    ds = TileDataset(a.data_dir, test["ID"].tolist(), mpps, labels=None)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    ids, probs = [], []
    for b_ids, _, p in predict_probs(model, loader, device, tta=a.tta):
        ids += b_ids
        probs += list(p)
    geoms = vectorize_many(probs, threshold, a.workers)
    write_submission(a.out, ids, geoms, expected_ids=test["ID"].tolist())
    print(f"Wrote {a.out}: {len(ids)} rows, threshold {threshold}, "
          f"non-empty {sum(not g.is_empty for g in geoms) / len(geoms):.1%}")


if __name__ == "__main__":
    main()
