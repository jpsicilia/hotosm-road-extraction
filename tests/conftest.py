import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

TRAIN_CSV = os.path.join(ROOT, "data", "zindi", "Train.csv")
TEST_CSV = os.path.join(ROOT, "data", "zindi", "Test.csv")
FOLDS_CSV = os.path.join(ROOT, "data", "splits", "folds.csv")  # versioned, always available
MOSAIC_CSV = os.path.join(ROOT, "data", "derived", "train_mosaic.csv")


def require(path):
    if not os.path.exists(path):
        pytest.skip(f"missing local data file {path}")
    return path
