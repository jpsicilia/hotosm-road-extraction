# Validation folds

`folds.csv` is the 5-fold partition behind every cross-validated result in this repository. It holds one row per
training tile (7,246), with identifiers only: no imagery and no labels.

| Column | Meaning |
| --- | --- |
| `ID` | Tile ID in the competition's `Train.csv` |
| `city` | City, inferred from `metres_per_pixel` |
| `mosaic` | Mosaic of neighbouring tiles it belongs to (750 mosaics, 3,452 tiles); empty if the tile has no known neighbour |
| `fold` | Fold in which the tile is used for validation (0–4: 1470, 1370, 1355, 1589 and 1462 tiles) |

## How it was generated

1. `scripts/adjacency.py` rebuilt the mosaics from the label lines that cross shared tile borders
   (`data/derived/train_mosaic.csv`).
2. `roadseg.cv.load_folds` split the tiles with `StratifiedGroupKFold` (5 folds, shuffled, seed 42), with the mosaics as
   groups and stratified by city. A tile without a mosaic is its own group.

**The result depends on the scikit-learn version.** Version 1.6.1, the one the Kaggle fold
kernels logged and `requirements.txt` pins, reproduces this partition, and so does 1.7.2; 1.9.1 gives a
different one (1449/1449/1449/1450/1449). This file was generated with 1.7.2 and checked against the validation IDs
saved by the training and test-time augmentation runs on Kaggle: they all match. To compare with the results of this
repository, read this file instead of recomputing the folds.
