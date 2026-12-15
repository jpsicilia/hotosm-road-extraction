"""Inference: probabilities (optional 8-way dihedral TTA), vectorisation, threshold search.

CLI (Kaggle): python -m roadseg.predict --data-dir DIR --test-csv Test.csv --checkpoint best.pt
              --out submission.csv [--tta] [--save-probs test_probs.npz]
              [--close-gaps-m X --prune-spurs-m Y]
The threshold is read from the checkpoint (chosen on validation with buffered F1 or the approximate
combined score, never with mask F1). The encoder too (older checkpoints: resnet34).
--save-probs keeps the float16 probability maps (compressed .npz) so that threshold and
post-processing can be tuned offline without a GPU (scripts/tune_offline.py).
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
from .metric import LengthCounts, apls_tile, combined_score, mean_defined, tile_counts, topo_tile, weighted_total
from .model import build_model
from .submission import write_submission
from .vectorize import vectorize

# 0.01-0.04 in steps of 0.01, then 0.05-0.80 in steps of 0.05 (4 Dec). E04 kept picking 0.20, the
# old lower edge; offline its approximate combined score peaks at 0.05, and the public LB confirmed
# 0.05 > 0.20 (0.50451, +0.010). Decision logged in Notion.
DEFAULT_THRESHOLDS = (0.01, 0.02, 0.03, 0.04) + tuple(np.round(np.arange(0.05, 0.81, 0.05), 2))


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


def save_probs(path: str, ids, mpps, probs) -> None:
    """Probability maps (N, H, W) as float16 in a compressed .npz, with their IDs and mpp."""
    np.savez_compressed(
        path,
        ids=np.asarray(ids, dtype=str),
        mpps=np.asarray(mpps, dtype=np.float64),
        probs=np.stack([np.asarray(p, dtype=np.float16) for p in probs]),
    )


def load_probs(path: str) -> tuple[list[str], list[float], np.ndarray]:
    """Inverse of `save_probs`: (ids, mpps, probs float16 (N, H, W))."""
    with np.load(path, allow_pickle=False) as z:
        return z["ids"].tolist(), z["mpps"].tolist(), z["probs"]


def _vectorize_prob(args):
    prob, threshold, mpp, close_gaps_m, prune_spurs_m = args
    prob = prob.astype(np.float32)
    return vectorize(prob >= threshold, field=prob, mpp=mpp, close_gaps_m=close_gaps_m, prune_spurs_m=prune_spurs_m)


def vectorize_many(
    probs: list[np.ndarray],
    threshold: float,
    workers: int = 0,
    mpps=None,
    close_gaps_m: float = 0.0,
    prune_spurs_m: float = 0.0,
) -> list:
    mpps = mpps if mpps is not None else [None] * len(probs)
    jobs = [(p, threshold, m, close_gaps_m, prune_spurs_m) for p, m in zip(probs, mpps)]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_vectorize_prob, jobs, chunksize=8))
    return [_vectorize_prob(j) for j in jobs]


SELECT_KEYS = {"f1": "f1_test_mix", "combined": "combined_test_mix"}


def _score_tile(args):
    """Worker: vectorise one probability map and score it against the truth."""
    prob, truth, mpp, threshold, topology = args
    prob = prob.astype(np.float32)
    pred = vectorize(prob >= threshold, field=prob)
    out = {"counts": tile_counts(pred, truth, mpp)}
    if topology:
        out["apls"] = apls_tile(pred, truth, mpp)
        out["topo"] = topo_tile(pred, truth, mpp)
    return out


def score_threshold(probs, truths, mpps, threshold: float, workers: int = 0, topology: bool = False) -> dict:
    """Buffered F1 overall, per city and weighted to the test mix, for one threshold.

    topology=True also computes the APPROXIMATE APLS / TOPO (metric.py) and the approximate
    combined score 0.5 F1 + 0.3 APLS + 0.2 TOPO, per city and weighted to the test mix.
    """
    jobs = [(p, t, m, threshold, topology) for p, t, m in zip(probs, truths, mpps)]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            tiles = list(ex.map(_score_tile, jobs, chunksize=8))
    else:
        tiles = [_score_tile(j) for j in jobs]
    return {"threshold": float(threshold), **summarise_tiles(tiles, mpps, topology)}


def summarise_tiles(tiles: list[dict], mpps, topology: bool = False) -> dict:
    """Aggregate per-tile results ({"counts", ["apls", "topo"]}) overall, per city and to the test mix."""
    total = LengthCounts()
    per_city: dict[str, LengthCounts] = {}
    by_city_tiles: dict[str, list] = {}
    for r, m in zip(tiles, mpps):
        c = city_of(m)
        total += r["counts"]
        per_city.setdefault(c, LengthCounts())
        per_city[c] += r["counts"]
        by_city_tiles.setdefault(c, []).append(r)
    city_f1 = {k: v.f1 for k, v in per_city.items()}
    row = {
        "f1": total.f1,
        "precision": total.precision,
        "recall": total.recall,
        "f1_by_city": city_f1,
        "f1_test_mix": weighted_total(city_f1),
    }
    if topology:
        apls = mean_defined(r["apls"] for r in tiles)
        topo = mean_defined(r["topo"] for r in tiles)
        city_apls = {c: mean_defined(r["apls"] for r in rs) for c, rs in by_city_tiles.items()}
        city_topo = {c: mean_defined(r["topo"] for r in rs) for c, rs in by_city_tiles.items()}
        city_comb = {c: combined_score(city_f1[c], city_apls[c], city_topo[c]) for c in city_f1}
        row.update(
            apls_approx=apls,
            topo_approx=topo,
            combined_approx=combined_score(total.f1, apls, topo),
            apls_by_city=city_apls,
            topo_by_city=city_topo,
            combined_by_city=city_comb,
            combined_test_mix=weighted_total(city_comb),
        )
    return row


def search_threshold(
    probs,
    truths,
    mpps,
    thresholds=DEFAULT_THRESHOLDS,
    workers: int = 0,
    select_by: str = "f1",
    report_topology: bool = True,
) -> tuple[dict, list[dict]]:
    """Pick the threshold maximising buffered F1 ("f1", default) or the APPROXIMATE combined
    score ("combined"), both weighted to the test city mix.

    With select_by="f1" the approximate APLS/TOPO are computed only for the chosen threshold
    (if report_topology), since they cost about 20 ms per tile.
    """
    key = SELECT_KEYS[select_by]
    topo_all = select_by == "combined"
    rows = [score_threshold(probs, truths, mpps, t, workers, topology=topo_all) for t in thresholds]
    best = max(rows, key=lambda r: r[key])
    if not topo_all and report_topology:
        best = score_threshold(probs, truths, mpps, best["threshold"], workers, topology=True)
        rows = [best if r["threshold"] == best["threshold"] else r for r in rows]
    return best, rows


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
    ap.add_argument("--save-probs", default=None, help="also write test probabilities (.npz, float16)")
    ap.add_argument("--close-gaps-m", type=float, default=0.0, help="post-processing, off by default")
    ap.add_argument("--prune-spurs-m", type=float, default=0.0, help="post-processing, off by default")
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(
        pretrained=False,
        encoder=ckpt.get("encoder", "resnet34"),
        vit_input=ckpt.get("vit_input", 448),
        orientation_classes=ckpt.get("orientation_classes", 0),
        input_scale=ckpt.get("input_scale", 1),
        line_head=ckpt.get("line_head", False),
        line_mix=ckpt.get("line_mix", 0.5),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    threshold = a.threshold if a.threshold is not None else ckpt["threshold"]

    test = pd.read_csv(a.test_csv, dtype={"metres_per_pixel": str})
    mpps = dict(zip(test["ID"], test["metres_per_pixel"].astype(float)))
    ds = TileDataset(a.data_dir, test["ID"].tolist(), mpps, labels=None)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    ids, tile_mpps, probs = [], [], []
    for b_ids, b_mpps, p in predict_probs(model, loader, device, tta=a.tta):
        ids += b_ids
        tile_mpps += b_mpps
        probs += list(p)
    if a.save_probs:
        save_probs(a.save_probs, ids, tile_mpps, probs)
        print(f"Wrote {a.save_probs}")
    geoms = vectorize_many(probs, threshold, a.workers, tile_mpps, a.close_gaps_m, a.prune_spurs_m)
    write_submission(a.out, ids, geoms, expected_ids=test["ID"].tolist())
    print(
        f"Wrote {a.out}: {len(ids)} rows, threshold {threshold}, close_gaps_m {a.close_gaps_m}, "
        f"prune_spurs_m {a.prune_spurs_m}, "
        f"non-empty {sum(not g.is_empty for g in geoms) / len(geoms):.1%}"
    )


if __name__ == "__main__":
    main()
