import pandas as pd
import pytest

from conftest import FOLDS_CSV, MOSAIC_CSV, require
from roadseg.cv import N_FOLDS, load_folds, split


@pytest.fixture(scope="module")
def folds():
    return load_folds(require(MOSAIC_CSV))


def test_every_tile_has_one_fold(folds):
    assert len(folds) == 7246
    assert folds["ID"].is_unique
    assert set(folds["fold"]) == set(range(N_FOLDS))


def test_no_group_overlap_between_folds(folds):
    assert (folds.groupby("group")["fold"].nunique() == 1).all()
    for k in range(N_FOLDS):
        tr, va = split(folds, k)
        assert not set(tr) & set(va)
        g_tr = set(folds.loc[folds["ID"].isin(tr), "group"])
        g_va = set(folds.loc[folds["ID"].isin(va), "group"])
        assert not g_tr & g_va


def test_mosaic_tiles_stay_together(folds):
    mosaic = pd.read_csv(MOSAIC_CSV)
    m = folds.merge(mosaic[["ID", "cluster"]], on="ID").dropna(subset=["cluster"])
    assert (m.groupby("cluster")["fold"].nunique() == 1).all()


def test_folds_are_balanced_and_stratified(folds):
    sizes = folds["fold"].value_counts()
    assert sizes.min() > 0.8 * len(folds) / N_FOLDS, sizes.to_dict()
    for city, sub in folds.groupby("city"):
        assert sub["fold"].nunique() == N_FOLDS, f"{city} missing from some fold"
    print("\n" + pd.crosstab(folds["fold"], folds["city"]).to_string())


def test_deterministic():
    a, b = load_folds(require(MOSAIC_CSV)), load_folds(MOSAIC_CSV)
    assert a.equals(b)


def test_versioned_folds_are_the_kaggle_partition():
    """data/splits/folds.csv must be the partition every result was computed on, whatever scikit-learn is installed."""
    saved = pd.read_csv(FOLDS_CSV)
    assert list(saved.columns) == ["ID", "city", "mosaic", "fold"]
    assert saved["ID"].is_unique
    assert saved["fold"].value_counts().sort_index().tolist() == [1470, 1370, 1355, 1589, 1462]
    assert (saved.dropna(subset=["mosaic"]).groupby("mosaic")["fold"].nunique() == 1).all()
