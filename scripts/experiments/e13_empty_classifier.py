#!/usr/bin/env python3
"""E13: tile classifier empty / with roads on out-of-fold TTA probabilities of the trio (CPU).

    .venv/bin/python scripts/experiments/e13_empty_classifier.py --out-dir outputs/e13

Criterion (Pablo, 10 Dec, fixed BEFORE running): adopted if it beats the simple rule "tile empty if max probability
< 0.4" by >= 0.003 in V1 combined~ (both-empty tile = 1 in APLS and TOPO), out-of-fold on the 5 folds.

Features per tile (trio mean = equal-weight mean of the ResNet / ConvNeXt / DINOv2 TTA probabilities): max, mean,
p90, p99; vectorised length (m) at 0.05 / 0.10 / 0.15 / 0.20; max of each encoder (agreement).
Models: logistic regression (standardised features, lengths as log1p) and a small tree (depth 3).
Decision: classifier says empty -> empty; says roads -> vectorise at the pixel threshold t; if that is empty, retry at a
lower t_low (0.03-0.10).

No leakage: outer loop over the 5 training folds (the Kaggle partition, read from the per-fold TTA files). Inside each
outer fold, the model, the probability cut-off and t_low are chosen on the 4 training folds only (their own
leave-one-fold-out predictions), then the model is fitted on those 4 folds and applied to the held-out fold.
Per-tile scores come from scripts/diagnose_empty.py (APPROXIMATE APLS / TOPO).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roadseg.predict import load_probs, load_truths, truths_for  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import diagnose_empty as de  # noqa: E402  (importable by name, so worker processes can unpickle de._tile)

SCORE_THRESHOLDS = [0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20]
BASE_THRESHOLDS = [0.10, 0.125, 0.15, 0.175, 0.20]
LOW_THRESHOLDS = [None, 0.03, 0.05, 0.075, 0.10]
LENGTH_THRESHOLDS = [0.05, 0.10, 0.15, 0.20]
CUTOFFS = np.round(np.arange(0.10, 0.91, 0.05), 2)
SIMPLE_PMAX = 0.4
FEATURES = ["max", "mean", "p90", "p99"] + [f"len_{t}" for t in LENGTH_THRESHOLDS] + ["max_r", "max_c", "max_d"]


def models():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "tree3": lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=0),
    }


def design(feat: pd.DataFrame) -> np.ndarray:
    X = feat[FEATURES].copy()
    for t in LENGTH_THRESHOLDS:
        X[f"len_{t}"] = np.log1p(X[f"len_{t}"])
    return X.to_numpy(np.float64)


def decide(tiles, idx, says_road, thr, t_low):
    """Rows for tiles idx under the classifier decisions."""
    rows = []
    for i, road in zip(idx, says_road):
        t = tiles[i]
        if not road:
            r = t["rows"][(thr, 0.0)]
            rows.append(de.empty_row(r, r["counts"][3]))
            continue
        r = t["rows"][(thr, 0.0)]
        if r["pred_empty"] and t_low is not None and t_low < thr:
            r = t["rows"][(t_low, 0.0)]
        rows.append(r)
    return rows


def simple_rows(tiles, idx, thr):
    out = []
    for i in idx:
        r = tiles[i]["rows"][(thr, 0.0)]
        out.append(de.empty_row(r, r["counts"][3]) if tiles[i]["pmax"] < SIMPLE_PMAX and not r["pred_empty"] else r)
    return out


def v1(rows, idx, mpps, gt_empty):
    return de.score(rows, [mpps[i] for i in idx], [gt_empty[i] for i in idx], "V1")["combined_mix"]


def fit_predict(name, X, y, tr, te):
    m = models()[name]()
    m.fit(X[tr], y[tr])
    return m.predict_proba(X[te])[:, 1]


def choose(tiles, X, y, folds, train_folds, mpps, gt_empty, thr, names):
    """Pick (model, cut-off, t_low) on the training folds with their own leave-one-fold-out predictions."""
    tr_idx = np.flatnonzero(np.isin(folds, train_folds))
    best = None
    for name in names:
        p = np.zeros(len(y))
        for f in train_folds:
            inner_tr = np.flatnonzero(np.isin(folds, [g for g in train_folds if g != f]))
            inner_te = np.flatnonzero(folds == f)
            p[inner_te] = fit_predict(name, X, y, inner_tr, inner_te)
        for c, tl in itertools.product(CUTOFFS, LOW_THRESHOLDS):
            s = v1(decide(tiles, tr_idx, p[tr_idx] >= c, thr, tl), tr_idx, mpps, gt_empty)
            if best is None or s > best[0]:
                best = (s, name, float(c), tl)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trio", default=os.path.join(ROOT, "outputs", "oof", "rcd_5f_tta.npz"))
    ap.add_argument(
        "--members",
        default="outputs/oof/resnet34_5f_tta.npz,outputs/oof/convnext_5f_tta.npz,outputs/oof/dinov2_5f_tta.npz",
    )
    ap.add_argument("--fold-files", default="outputs/tta/rc/tta/resnet34_fold{k}_val_tta.npz")
    ap.add_argument("--train-csv", default=os.path.join(ROOT, "data", "zindi", "Train.csv"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    ids, mpps, probs = load_probs(a.trio)
    pos = {t: k for k, t in enumerate(ids)}
    folds = np.full(len(ids), -1)
    for k in range(5):
        for t in np.load(os.path.join(ROOT, a.fold_files.format(k=k)))["ids"]:
            folds[pos[str(t)]] = k
    assert (folds >= 0).all(), "every tile needs a fold"

    cache = os.path.join(a.out_dir, "tiles.pkl")  # our own cache, written by this script (trusted)
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            tiles = pickle.load(f)
    else:
        labels, _ = load_truths(a.train_csv)
        truths = truths_for(ids, labels)
        jobs = ((probs[i], truths[i], mpps[i], SCORE_THRESHOLDS, [0.0]) for i in range(len(ids)))
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            tiles = list(ex.map(de._tile, jobs, chunksize=16))
        with open(cache, "wb") as f:
            pickle.dump(tiles, f)

    feat = pd.DataFrame({"ID": ids, "fold": folds})
    flat = probs.reshape(len(ids), -1).astype(np.float32)
    feat["max"] = flat.max(axis=1)
    feat["mean"] = flat.mean(axis=1)
    feat["p90"] = np.percentile(flat, 90, axis=1)
    feat["p99"] = np.percentile(flat, 99, axis=1)
    del flat
    for t in LENGTH_THRESHOLDS:
        feat[f"len_{t}"] = [tl["rows"][(t, 0.0)]["len_m"] for tl in tiles]
    for col, path in zip(("max_r", "max_c", "max_d"), a.members.split(",")):
        mi, _, mp = load_probs(os.path.join(ROOT, path))
        mpos = {t: k for k, t in enumerate(mi)}
        mx = mp.reshape(len(mi), -1).max(axis=1)
        feat[col] = [float(mx[mpos[t]]) for t in ids]
        del mp
    gt_empty = [t["gt_empty"] for t in tiles]
    y = (~np.asarray(gt_empty)).astype(int)
    X = design(feat)
    feat["gt_road"] = y
    feat.to_csv(os.path.join(a.out_dir, "features.csv"), index=False)

    all_idx = np.arange(len(ids))
    results, choices = [], []
    oof_p = {name: np.zeros(len(ids)) for name in models()}
    for name in models():
        for k in range(5):
            te = np.flatnonzero(folds == k)
            oof_p[name][te] = fit_predict(name, X, y, np.flatnonzero(folds != k), te)
    for thr in BASE_THRESHOLDS:
        base = v1([tiles[i]["rows"][(thr, 0.0)] for i in all_idx], all_idx, mpps, gt_empty)
        simple = v1(simple_rows(tiles, all_idx, thr), all_idx, mpps, gt_empty)
        # Nested (honest): model, cut-off and t_low chosen inside each outer fold.
        rows = [None] * len(ids)
        for k in range(5):
            s, name, c, tl = choose(
                tiles, X, y, folds, [f for f in range(5) if f != k], mpps, gt_empty, thr, list(models())
            )
            te = np.flatnonzero(folds == k)
            for i, r in zip(te, decide(tiles, te, oof_p[name][te] >= c, thr, tl)):
                rows[i] = r
            choices.append({"threshold": thr, "fold": k, "model": name, "cutoff": c, "t_low": tl, "train_v1": s})
        nested = v1(rows, all_idx, mpps, gt_empty)
        res = {
            "threshold": thr,
            "v1_no_rule": base,
            "v1_simple_pmax04": simple,
            "v1_e13_nested": nested,
            "gain_vs_simple": nested - simple,
            "e13_pred_empty": int(sum(r["pred_empty"] for r in rows)),
        }
        # Fixed variants, for information only (selection on the whole OOF: optimistic).
        for name, c, tl in itertools.product(models(), (0.3, 0.4, 0.5, 0.6), LOW_THRESHOLDS):
            rr = decide(tiles, all_idx, oof_p[name] >= c, thr, tl)
            res[f"{name}_c{c}_low{tl}"] = v1(rr, all_idx, mpps, gt_empty)
        results.append(res)
        print(
            f"thr {thr}: no rule {base:.4f} | simple {simple:.4f} | E13 nested {nested:.4f} ({nested - simple:+.4f})",
            flush=True,
        )
    pd.DataFrame(results).to_csv(os.path.join(a.out_dir, "results.csv"), index=False)
    pd.DataFrame(choices).to_csv(os.path.join(a.out_dir, "choices.csv"), index=False)
    from sklearn.metrics import roc_auc_score

    auc = {name: float(roc_auc_score(y, p)) for name, p in oof_p.items()}
    auc["max_only"] = float(roc_auc_score(y, feat["max"]))
    with open(os.path.join(a.out_dir, "auc.json"), "w") as f:
        json.dump(auc, f, indent=1)
    print("OOF AUC", auc)


if __name__ == "__main__":
    main()
