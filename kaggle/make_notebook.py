#!/usr/bin/env python3
"""Generate the Kaggle training notebook and its kernel-metadata.json.

    python kaggle/make_notebook.py --mode smoke   # 2 epochs, catches errors before the long run
    python kaggle/make_notebook.py --mode full    # 30 epochs

Writes kaggle/notebook/hotosm_train.ipynb and kaggle/notebook/kernel-metadata.json.
Push with:  kaggle kernels push -p kaggle/notebook
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OWNER = "pablosicilia"
SRC_DATASET = f"{OWNER}/hotosm-roadseg-src"
DATASETS = [f"{OWNER}/road-extrension-data-train",  # sic: the typo is in the real slug
            f"{OWNER}/road-extension-data-test", SRC_DATASET]
MODES = {
    "smoke": {"EPOCHS": 2, "SELECT_BY": "f1", "USE_TTA": False},
    "full": {"EPOCHS": 30, "SELECT_BY": "f1", "USE_TTA": False},
}

CELLS = [
    ("markdown", """# HOTOSM road segmentation: train fold 0 (D2) and predict

Built from the private `roadseg` package (dataset `{src}`). U-Net ResNet-34 with torchvision ImageNet
weights (needs **Internet on**), 5 px bands at 256 px, city-weighted sampling and D6 augmentations.
Checkpoint and threshold are chosen on fold 0 with buffered F1 at 1 m (or the APPROXIMATE combined
score if `SELECT_BY = "combined"`), never with mask F1. Output: `/kaggle/working/submission.csv`.

Mode: **{mode}**. `smoke` = 2 epochs to catch errors before the long run."""),
    ("code", """MODE = "{mode}"
EPOCHS = {EPOCHS}
SELECT_BY = "{SELECT_BY}"  # "f1" (default, buffered F1 at 1 m) or "combined" (approximate 0.5 F1 + 0.3 APLS + 0.2 TOPO)
USE_TTA = {USE_TTA}  # 8-way TTA at test time; the threshold is chosen WITHOUT TTA, so keep False until validated
FOLD = 0
BATCH_SIZE = 16
LR = 3e-4
WORKERS = 4
SEED = 42
LIMIT_TRAIN = 0  # debug only: 0 = all tiles
LIMIT_VAL = 0"""),
    ("code", """# Dependencies: install smp BEFORE importing torch, then check pip did not replace torch.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.6.0"], check=True)
import torch, torchvision
print("torch", torch.__version__, "torchvision", torchvision.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "Turn on a GPU accelerator"
"""),
    ("code", """# Merge train and test into one DATA_DIR with symlinks (train and test are separate datasets).
import glob, os
INPUT = "/kaggle/input"
zindi_dirs = sorted({os.path.dirname(p) for p in glob.glob(f"{INPUT}/**/zindi/images", recursive=True)})
print("zindi folders:", zindi_dirs)
DATA_DIR = "/kaggle/working/zindi"
os.makedirs(f"{DATA_DIR}/images", exist_ok=True)
for d in zindi_dirs:
    for name in os.listdir(d):
        if name.endswith(".csv") or name.endswith(".txt"):
            dst = f"{DATA_DIR}/{name}"
            if not os.path.lexists(dst):
                os.symlink(f"{d}/{name}", dst)
    for name in os.listdir(f"{d}/images"):
        dst = f"{DATA_DIR}/images/{name}"
        if not os.path.lexists(dst):
            os.symlink(f"{d}/images/{name}", dst)
n_images = len(os.listdir(f"{DATA_DIR}/images"))
print("images:", n_images, "| files:", sorted(f for f in os.listdir(DATA_DIR) if f != "images"))
assert n_images == 11794, n_images
for f in ("Train.csv", "Test.csv"):
    assert os.path.exists(f"{DATA_DIR}/{f}"), f
"""),
    ("code", """# Code: copy the roadseg package (private dataset) to a writable folder and import it.
import shutil
pkg = glob.glob(f"{INPUT}/**/roadseg/__init__.py", recursive=True)
assert len(pkg) == 1, pkg
SRC_ROOT = os.path.dirname(os.path.dirname(pkg[0]))
CODE_DIR = "/kaggle/working/code"
shutil.copytree(f"{SRC_ROOT}/roadseg", f"{CODE_DIR}/roadseg", dirs_exist_ok=True)
MOSAIC_CSV = glob.glob(f"{INPUT}/**/train_mosaic.csv", recursive=True)[0]
sys.path.insert(0, CODE_DIR)
version = open(f"{SRC_ROOT}/VERSION").read().strip() if os.path.exists(f"{SRC_ROOT}/VERSION") else "unknown"
print("roadseg version:", version, "| mosaic:", MOSAIC_CSV)
"""),
    ("code", """# Fail early if the ImageNet weights cannot be downloaded (Internet must be on).
from torchvision.models import ResNet34_Weights, resnet34
resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
print("torchvision weights:", ResNet34_Weights.IMAGENET1K_V1.url)
from roadseg.cv import load_folds
folds = load_folds(MOSAIC_CSV)
print(folds.groupby(["fold", "city"]).size().unstack())
"""),
    ("code", """# Train. Runs as a subprocess so DataLoader workers and the metric process pool behave as on the CLI.
def run(cmd):
    env = {**os.environ, "PYTHONPATH": CODE_DIR}
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed with code {p.returncode}")

OUT = "/kaggle/working/run"
run([sys.executable, "-m", "roadseg.train", "--data-dir", DATA_DIR, "--train-csv", f"{DATA_DIR}/Train.csv",
     "--mosaic-csv", MOSAIC_CSV, "--fold", str(FOLD), "--epochs", str(EPOCHS), "--batch-size", str(BATCH_SIZE),
     "--lr", str(LR), "--workers", str(WORKERS), "--seed", str(SEED), "--select-by", SELECT_BY, "--out", OUT,
     "--limit-train", str(LIMIT_TRAIN), "--limit-val", str(LIMIT_VAL)])
"""),
    ("code", """# Validation summary (fold 0). APLS / TOPO / combined are APPROXIMATIONS (metric.py).
import json
import pandas as pd
h = json.load(open(f"{OUT}/history.json"))
rows = [{"epoch": r["epoch"], "loss": r["train_loss"], "f1": r["val"]["f1"], "f1_mix": r["val"]["f1_test_mix"],
         "thr": r["val"]["threshold"], **{f"f1_{k}": v for k, v in r["val"]["f1_by_city"].items()},
         "apls~": r["val"].get("apls_approx"), "topo~": r["val"].get("topo_approx"),
         "combined~_mix": r["val"].get("combined_test_mix"), "sec": r["seconds"]} for r in h["history"] if "val" in r]
display(pd.DataFrame(rows).round(4))
print("best:", json.dumps(h["best"], indent=1))
"""),
    ("code", """# Predict the test set with the best checkpoint and its threshold; write and validate submission.csv.
SUB = "/kaggle/working/submission.csv"
cmd = [sys.executable, "-m", "roadseg.predict", "--data-dir", DATA_DIR, "--test-csv", f"{DATA_DIR}/Test.csv",
       "--checkpoint", f"{OUT}/best.pt", "--out", SUB, "--workers", str(WORKERS)]
run(cmd + (["--tta"] if USE_TTA else []))

from roadseg.submission import check_submission
test_ids = pd.read_csv(f"{DATA_DIR}/Test.csv")["ID"]
errors = check_submission(SUB, test_ids)
assert not errors, errors[:10]
sub = pd.read_csv(SUB, keep_default_na=False)
print(f"submission OK: {len(sub)} rows, non-empty {(sub.geometry != 'MULTILINESTRING EMPTY').mean():.1%} "
      f"(E00 starter: 59.6 %)")
display(sub.head())
"""),
]


def build(mode: str) -> dict:
    params = {**MODES[mode], "mode": mode, "src": SRC_DATASET}
    cells = []
    for kind, text in CELLS:
        src = text.format(**params) if kind == "markdown" or "{mode}" in text else text
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                        "language": "python"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(MODES), default="smoke")
    a = ap.parse_args()
    out = os.path.join(HERE, "notebook")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "hotosm_train.ipynb"), "w") as f:
        json.dump(build(a.mode), f, indent=1)
    meta = {"id": f"{OWNER}/hotosm-roadseg-train", "title": "hotosm-roadseg-train",
            "code_file": "hotosm_train.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": DATASETS, "competition_sources": [], "kernel_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {out}/hotosm_train.ipynb ({a.mode}) and kernel-metadata.json")


if __name__ == "__main__":
    main()
