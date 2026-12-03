"""D2 validation split: StratifiedGroupKFold, 5 folds, groups = mosaics of neighbouring tiles.

Groups come from data/derived/train_mosaic.csv (column `cluster`, built by scripts/adjacency.py);
tiles without a mosaic are their own group. Stratified by city (= metres_per_pixel band).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import SEED, city_of

N_FOLDS = 5


def make_folds(mosaic: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    """Return a frame with columns ID, city, group, fold (0..n_folds-1)."""
    df = mosaic[["ID", "mpp", "cluster"]].copy()
    df["city"] = df["mpp"].map(city_of)
    df["group"] = np.where(df["cluster"].isna(), "solo_" + df["ID"],
                           "mosaic_" + df["cluster"].astype("Int64").astype(str))
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(sgkf.split(df, y=df["city"], groups=df["group"])):
        df.iloc[val_idx, df.columns.get_loc("fold")] = k
    return df[["ID", "city", "group", "fold"]]


def load_folds(mosaic_csv: str, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    return make_folds(pd.read_csv(mosaic_csv), n_folds, seed)


def split(folds: pd.DataFrame, fold: int) -> tuple[list[str], list[str]]:
    """(train IDs, validation IDs) for one fold."""
    val = folds["fold"] == fold
    return folds.loc[~val, "ID"].tolist(), folds.loc[val, "ID"].tolist()
