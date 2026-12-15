#!/usr/bin/env python3
"""Generate the Kaggle training notebook and its kernel-metadata.json.

    python kaggle/make_notebook.py --mode smoke   # 2 epochs, catches errors before the long run
    python kaggle/make_notebook.py --mode full    # 30 epochs
    python kaggle/make_notebook.py --mode dinov2  # DINOv2 ViT-S/14 encoder: only after the forum declaration (D7)
    python kaggle/make_notebook.py --mode folds_resnet34   # folds 1-4 one after another, own kernel
    python kaggle/make_notebook.py --mode folds_convnext
    python kaggle/make_notebook.py --mode folds_dinov2

Writes kaggle/notebook/hotosm_train.ipynb and kaggle/notebook/kernel-metadata.json.
Push with:  kaggle kernels push -p kaggle/notebook
"""

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OWNER = "pablosicilia"
SRC_DATASET = f"{OWNER}/hotosm-roadseg-src"
DATASETS = [
    f"{OWNER}/road-extrension-data-train",  # sic: the typo is in the real slug
    f"{OWNER}/road-extension-data-test",
    SRC_DATASET,
]
_BASE = {
    "SELECT_BY": "f1",
    "USE_TTA": False,
    "ENCODER": "resnet34",
    "ENCODER_LR_MULT": 1.0,
    "LR": 3e-4,
    "SAVE_PROBS": True,
    "CLOSE_GAPS_M": 0.0,
    "PRUNE_SPURS_M": 0.0,
    "MAX_HOURS": 0.0,
    "VIT_INPUT": 448,
    "EVAL_EVERY": 1,
    "NO_TOPOLOGY": False,
    "ORIENT_WEIGHT": 0.0,
    "EXTRA_PER_BATCH": 0,
    "INPUT_SCALE": 1,
    "LINE_WEIGHT": 0.0,
    "LINE_SIGMA": 1.0,
    "LINE_MIX": 0.5,
    "NO_CITY_WEIGHTS": False,
}
MODES = {
    "smoke": {**_BASE, "EPOCHS": 2},
    "full": {**_BASE, "EPOCHS": 30},
    # D7 (3 Dec): allowed, but only after DINOv2 is declared on the forum.
    # E06 / E07 (Pablo, 6 Dec): validate every 2 epochs + the last, F1 only during training (APLS/TOPO
    # offline), guard at epoch 2: stop if the projected run exceeds 4 h (DINOv2) / 2.5 h (ConvNeXt).
    "dinov2": {
        **_BASE,
        "EPOCHS": 30,
        "ENCODER": "dinov2_vits14",
        "ENCODER_LR_MULT": 0.1,
        "MAX_HOURS": 4.0,
        "EVAL_EVERY": 2,
        "NO_TOPOLOGY": True,
    },
    "convnext": {
        **_BASE,
        "EPOCHS": 30,
        "ENCODER": "convnext_small",
        "MAX_HOURS": 2.5,
        "EVAL_EVERY": 2,
        "NO_TOPOLOGY": True,
    },
    # E09 (Pablo, 7 Dec): ResNet-34 fold 0 as E04, new validation (5 thresholds, F1 only, every 2 epochs),
    # plus a road-orientation head (36 classes, cross-entropy on road pixels, weight 0.5). Own kernel.
    "orient": {**_BASE, "EPOCHS": 30, "MAX_HOURS": 2.0, "EVAL_EVERY": 2, "NO_TOPOLOGY": True, "ORIENT_WEIGHT": 0.5},
    # E10 (Pablo, 8 Dec): E06 v5 (DINOv2 448, 30 epochs, encoder lr x 0.1, validation every 2 epochs, guard 4 h)
    # plus SpaceNet 3 tiles (Khartoum, Shanghai, Vegas) as 5 of every 16 tiles per batch (31 %), same 361
    # batches per epoch as E06; validation on our fold-0 tiles only. Tiles from the CPU kernel (pinned version).
    "e10": {
        **_BASE,
        "EPOCHS": 30,
        "ENCODER": "dinov2_vits14",
        "ENCODER_LR_MULT": 0.1,
        "MAX_HOURS": 4.0,
        "EVAL_EVERY": 2,
        "NO_TOPOLOGY": True,
        "EXTRA_PER_BATCH": 5,
    },
    # E12 (Pablo, 10 Dec; D7 updated): DINOv3 ViT-L/16 SAT-493M at 256 px, fold 0, 20 epochs, encoder lr x 0.1,
    # validation from epoch 4 (default) every 2 epochs, guard 2.8 h at epoch 4, val and test probabilities saved.
    "e12": {
        **_BASE,
        "EPOCHS": 20,
        "ENCODER": "dinov3_vitl16_sat",
        "ENCODER_LR_MULT": 0.1,
        "MAX_HOURS": 2.8,
        "EVAL_EVERY": 2,
        "NO_TOPOLOGY": True,
        "VIT_INPUT": 256,
    },
    # E11 (Pablo, 9 Dec): ResNet-34 fold 0 as E04 with the new validation (as E09 without the orientation head),
    # tile enlarged x2 (256 -> 512, bilinear) before the network, logits back to 256 before loss and vectoriser.
    # Pablo's budget: launch only if <= 2 h; estimate ~2.0 h (1.6-2.8 h), so the guard enforces it at epoch 4.
    "e11": {**_BASE, "EPOCHS": 30, "MAX_HOURS": 2.0, "EVAL_EVERY": 2, "NO_TOPOLOGY": True, "INPUT_SCALE": 2},
}
MODES["e12_b"] = MODES["e12"]  # E12 relaunched unchanged in its own kernel
# E14 / E15 (Pablo, 10 Dec; criteria in docs/EXPERIMENTS.md): ResNet-34 fold 0 as E04 with the new validation (as E11 without the
# input scale). E14: second head for a soft centre line (sigma 1 px), inference on the 0.5 / 0.5 mix of the two maps.
# E15: D6 city sampling weights off (uniform sampling; Freetown is 92 % of test).
MODES["e14"] = {**_BASE, "EPOCHS": 30, "MAX_HOURS": 2.0, "EVAL_EVERY": 2, "NO_TOPOLOGY": True, "LINE_WEIGHT": 1.0}
MODES["e15"] = {**_BASE, "EPOCHS": 30, "MAX_HOURS": 2.0, "EVAL_EVERY": 2, "NO_TOPOLOGY": True, "NO_CITY_WEIGHTS": True}
# E16 (10 Dec): E12 (DINOv3 ViT-L/16 SAT, 256 px, encoder lr x 0.1) with an ImageNet ResNet-34 full-resolution branch for
# the 1/2 and 1/4 skips; 14 epochs (E12's best epoch was 14 of 20).
MODES["e16"] = {**MODES["e12"], "EPOCHS": 14, "ENCODER": "dinov3_vitl16_sat_r34", "MAX_HOURS": 2.2}
EXP_KERNELS = {m: f"{OWNER}/hotosm-roadseg-{m}" for m in ("e14", "e15", "e16")}

CELLS = [
    (
        "markdown",
        """# HOTOSM road segmentation: train fold 0 (D2) and predict

Built from the private `roadseg` package (dataset `{src}`). U-Net ResNet-34 with torchvision ImageNet
weights (needs **Internet on**), 5 px bands at 256 px, city-weighted sampling and D6 augmentations.
Checkpoint and threshold are chosen on fold 0 with buffered F1 at 1 m (or the APPROXIMATE combined
score if `SELECT_BY = "combined"`), never with mask F1. Output: `/kaggle/working/submission.csv`.

Mode: **{mode}**. `smoke` = 2 epochs to catch errors before the long run.""",
    ),
    (
        "code",
        """MODE = "{mode}"
EPOCHS = {EPOCHS}
SELECT_BY = "{SELECT_BY}"  # "f1" (default, buffered F1 at 1 m) or "combined" (approximate 0.5 F1 + 0.3 APLS + 0.2 TOPO)
USE_TTA = {USE_TTA}  # 8-way TTA at test time; the threshold is chosen WITHOUT TTA, so keep False until validated
ENCODER = "{ENCODER}"  # "resnet34" or "dinov2_vits14" (D7; DINOv2 only once declared on the forum)
ENCODER_LR_MULT = {ENCODER_LR_MULT}  # encoder lr = LR * this
VIT_INPUT = {VIT_INPUT}  # dinov2 only: 448 (8 px/token) or 336 (10.7 px/token, ~1.8x fewer tokens)
SAVE_PROBS = {SAVE_PROBS}  # float16 .npz of fold-0 validation and test probabilities, for offline tuning
CLOSE_GAPS_M = {CLOSE_GAPS_M}  # vectoriser post-processing (0 = off); tune with scripts/tune_offline.py
PRUNE_SPURS_M = {PRUNE_SPURS_M}
MAX_HOURS = {MAX_HOURS}  # stop at the guard epoch (4) if the projected run is longer (0 = off)
EVAL_EVERY = {EVAL_EVERY}  # validate every N epochs and at the last one
NO_TOPOLOGY = {NO_TOPOLOGY}  # True: F1 only during training; approximate APLS/TOPO offline
INPUT_SCALE = {INPUT_SCALE}  # E11: tile enlarged xN (bilinear) before the network, logits back to 256 (1 = off)
ORIENT_WEIGHT = {ORIENT_WEIGHT}  # E09: weight of the road-orientation head loss (0 = off); masks only at inference
EXTRA_PER_BATCH = {EXTRA_PER_BATCH}  # E10: SpaceNet tiles in every batch of BATCH_SIZE (0 = off)
LINE_WEIGHT = {LINE_WEIGHT}  # E14: weight of the soft centre-line head (0 = off)
LINE_SIGMA = {LINE_SIGMA}  # E14: sigma (px) of the centre-line target
LINE_MIX = {LINE_MIX}  # E14: inference map = mix x band + (1 - mix) x line
NO_CITY_WEIGHTS = {NO_CITY_WEIGHTS}  # E15: True = uniform sampling (D6 city weights off)
FOLD = 0
BATCH_SIZE = 16
LR = {LR}
WORKERS = 4
SEED = 42
LIMIT_TRAIN = 0  # debug only: 0 = all tiles
LIMIT_VAL = 0""",
    ),
    (
        "code",
        """# Dependencies: install smp BEFORE importing torch, then check pip did not replace torch.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.6.0"], check=True)
if "dinov3" in ENCODER:  # E12: the DINOv3 tags need timm >= 1.0.20
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0.20"], check=True)
import torch, torchvision
print("torch", torch.__version__, "torchvision", torchvision.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "Turn on a GPU accelerator"
""",
    ),
    (
        "code",
        """# Merge train and test into one DATA_DIR with symlinks (train and test are separate datasets).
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
""",
    ),
    (
        "code",
        """# Code: copy the roadseg package (private dataset) to a writable folder and import it.
import shutil
# Only the code dataset has a VERSION file next to roadseg/ (a kernel output used as input has a copy too).
pkg = [p for p in glob.glob(f"{INPUT}/**/roadseg/__init__.py", recursive=True)
       if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), "VERSION"))]
assert len(pkg) == 1, pkg
SRC_ROOT = os.path.dirname(os.path.dirname(pkg[0]))
CODE_DIR = "/kaggle/working/code"
shutil.copytree(f"{SRC_ROOT}/roadseg", f"{CODE_DIR}/roadseg", dirs_exist_ok=True)
MOSAIC_CSV = f"{SRC_ROOT}/derived/train_mosaic.csv"
sys.path.insert(0, CODE_DIR)
version = open(f"{SRC_ROOT}/VERSION").read().strip() if os.path.exists(f"{SRC_ROOT}/VERSION") else "unknown"
print("roadseg version:", version, "| mosaic:", MOSAIC_CSV)
""",
    ),
    (
        "code",
        """# Fail early if the pretrained weights cannot be downloaded (Internet must be on).
if ENCODER == "resnet34":
    from torchvision.models import ResNet34_Weights, resnet34
    resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    print("torchvision weights:", ResNet34_Weights.IMAGENET1K_V1.url)
else:
    import timm
    from roadseg.model import CONVNEXT_TIMM_TAG, DINOV2_TIMM_NAME, DINOV3_SAT_TAG, build_model
    tag = {"dinov2_vits14": DINOV2_TIMM_NAME, "convnext_small": CONVNEXT_TIMM_TAG,
           "dinov3_vitl16_sat": DINOV3_SAT_TAG, "dinov3_vitl16_sat_r34": DINOV3_SAT_TAG}[ENCODER]
    if "dinov3" in ENCODER:  # D7 condition (a): download without any token; keep the licence with the outputs
        for k in [k for k in os.environ if "HF_TOKEN" in k or ("HUGGING" in k and "TOKEN" in k)]:
            os.environ.pop(k)
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(f"timm/{DINOV3_SAT_TAG}", "LICENSE.md", token=False),
                    "/kaggle/working/DINOv3_LICENSE.md")
    m = build_model(pretrained=True, encoder=ENCODER, vit_input=VIT_INPUT)
    cfg = timm.models.get_pretrained_cfg(tag).to_dict()
    print(ENCODER, "weights:", tag, "| hub:", cfg.get("hf_hub_id"), "| licence:", cfg.get("license"))
    del m
from roadseg.cv import load_folds
folds = load_folds(MOSAIC_CSV)
print(folds.groupby(["fold", "city"]).size().unstack())
""",
    ),
    (
        "code",
        """# Train. Runs as a subprocess so DataLoader workers and the metric process pool behave as on the CLI.
def run(cmd):
    env = {**os.environ, "PYTHONPATH": CODE_DIR}
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed with code {p.returncode}")

# Pre-read every image once so epoch 1 measures compute, not cold disk reads. E04's epoch 1 took
# 1923 s vs a 147 s median, which would make the --max-hours projection after epoch 1 meaningless.
import time
from concurrent.futures import ThreadPoolExecutor
def _read(path):
    with open(path, "rb") as fh:
        return len(fh.read())
t0 = time.time()
paths = [f"{DATA_DIR}/images/{n}" for n in os.listdir(f"{DATA_DIR}/images")]
with ThreadPoolExecutor(16) as ex:
    nbytes = sum(ex.map(_read, paths))
print(f"pre-read {len(paths)} images, {nbytes / 2**30:.2f} GiB in {time.time() - t0:.0f} s", flush=True)

OUT = "/kaggle/working/run"
EXTRA_ARGS = []
if EXTRA_PER_BATCH:  # E10: SpaceNet tiles from the attached CPU kernel output (images.tar + tiles.csv)
    import tarfile
    found = glob.glob(f"{INPUT}/**/hotosm-roadseg-spacenet/**/tiles.csv", recursive=True)
    assert len(found) == 1, found
    SN_DIR, SN_LOCAL = os.path.dirname(found[0]), "/kaggle/tmp_spacenet"
    os.makedirs(SN_LOCAL, exist_ok=True)
    t0 = time.time()
    with tarfile.open(f"{SN_DIR}/images.tar") as tf:
        tf.extractall(SN_LOCAL)
    n_sn = len(os.listdir(f"{SN_LOCAL}/images"))
    print(f"SpaceNet tiles: {n_sn} images extracted in {time.time() - t0:.0f} s from {SN_DIR}", flush=True)
    EXTRA_ARGS = ["--extra-data-dir", SN_LOCAL, "--extra-csv", f"{SN_DIR}/tiles.csv",
                  "--extra-per-batch", str(EXTRA_PER_BATCH)]
run([sys.executable, "-m", "roadseg.train", "--data-dir", DATA_DIR, "--train-csv", f"{DATA_DIR}/Train.csv",
     "--mosaic-csv", MOSAIC_CSV, "--fold", str(FOLD), "--epochs", str(EPOCHS), "--batch-size", str(BATCH_SIZE),
     "--lr", str(LR), "--workers", str(WORKERS), "--seed", str(SEED), "--select-by", SELECT_BY, "--out", OUT,
     "--limit-train", str(LIMIT_TRAIN), "--limit-val", str(LIMIT_VAL),
     "--encoder", ENCODER, "--encoder-lr-mult", str(ENCODER_LR_MULT), "--max-hours", str(MAX_HOURS),
     "--vit-input", str(VIT_INPUT), "--eval-every", str(EVAL_EVERY), "--orientation-weight", str(ORIENT_WEIGHT),
     "--input-scale", str(INPUT_SCALE), "--line-weight", str(LINE_WEIGHT), "--line-sigma", str(LINE_SIGMA),
     "--line-mix", str(LINE_MIX)]
    + (["--no-city-weights"] if NO_CITY_WEIGHTS else [])
    + (["--no-topology-report"] if NO_TOPOLOGY else [])
    + (["--save-val-probs", "/kaggle/working/val_probs.npz"] if SAVE_PROBS else []) + EXTRA_ARGS)
""",
    ),
    (
        "code",
        """# Validation summary (fold 0). APLS / TOPO / combined are APPROXIMATIONS (metric.py).
import json
import pandas as pd
h = json.load(open(f"{OUT}/history.json"))
rows = [{"epoch": r["epoch"], "loss": r["train_loss"], "f1": r["val"]["f1"], "f1_mix": r["val"]["f1_test_mix"],
         "thr": r["val"]["threshold"], **{f"f1_{k}": v for k, v in r["val"]["f1_by_city"].items()},
         "apls~": r["val"].get("apls_approx"), "topo~": r["val"].get("topo_approx"),
         "combined~_mix": r["val"].get("combined_test_mix"), "sec": r["seconds"]} for r in h["history"] if "val" in r]
display(pd.DataFrame(rows).round(4))
print("best:", json.dumps(h["best"], indent=1))
""",
    ),
    (
        "code",
        """# Predict the test set with the best checkpoint and its threshold; write and validate submission.csv.
SUB = "/kaggle/working/submission.csv"
cmd = [sys.executable, "-m", "roadseg.predict", "--data-dir", DATA_DIR, "--test-csv", f"{DATA_DIR}/Test.csv",
       "--checkpoint", f"{OUT}/best.pt", "--out", SUB, "--workers", str(WORKERS),
       "--close-gaps-m", str(CLOSE_GAPS_M), "--prune-spurs-m", str(PRUNE_SPURS_M)]
cmd += ["--save-probs", "/kaggle/working/test_probs.npz"] if SAVE_PROBS else []
run(cmd + (["--tta"] if USE_TTA else []))
for f in ("val_probs.npz", "test_probs.npz"):
    if os.path.exists(f"/kaggle/working/{f}"):
        print(f, f"{os.path.getsize(f'/kaggle/working/{f}') / 2**20:.0f} MB")

from roadseg.submission import check_submission
test_ids = pd.read_csv(f"{DATA_DIR}/Test.csv")["ID"]
errors = check_submission(SUB, test_ids)
assert not errors, errors[:10]
sub = pd.read_csv(SUB, keep_default_na=False)
print(f"submission OK: {len(sub)} rows, non-empty {(sub.geometry != 'MULTILINESTRING EMPTY').mean():.1%} "
      f"(E00 starter: 59.6 %)")
display(sub.head())
""",
    ),
]


TRAIN_KERNEL = f"{OWNER}/hotosm-roadseg-train"
PROBS_KERNEL = f"{OWNER}/hotosm-roadseg-probs"
TIMING_KERNEL = f"{OWNER}/hotosm-roadseg-timing"
# DINOv3 ViT-L/16 timing (Pablo, 7 Dec): architecture only, no weights (D7), own kernel.
TIMING_DINOV3_KERNEL = f"{OWNER}/hotosm-roadseg-timing-dinov3"
TIMING_DINOV2_LARGE_KERNEL = f"{OWNER}/hotosm-roadseg-timing-dinov2-large"
TIMING_CONFIGS = {
    "timing": "resnet34_256,dinov2_448,dinov2_336,convnext_small_256",
    "timing_dinov3": "dinov3_vitl16_256,dinov3_vitl16_448",
    "timing_dinov2_large": "dinov2b_448,dinov2b_336,dinov2l_448,dinov2l_336",
}
ORIENT_KERNEL = f"{OWNER}/hotosm-roadseg-orient"
E10_KERNEL = f"{OWNER}/hotosm-roadseg-e10"
E11_KERNEL = f"{OWNER}/hotosm-roadseg-e11"
E12_KERNEL = f"{OWNER}/hotosm-roadseg-e12"
E12B_KERNEL = f"{OWNER}/hotosm-roadseg-e12-b"  # E12 relaunched (10 Dec): hotosm-roadseg-e12 v1 cancelled while queued
SPACENET_KERNEL = f"{OWNER}/hotosm-roadseg-spacenet"  # CPU only: SpaceNet 3 tiles for E10
SPACENET_VERSION = 1  # pinned version of the CPU kernel output that E10 reads (checked overlays)
SPACENET_CELLS = [
    (
        "markdown",
        """# HOTOSM road segmentation: SpaceNet 3 Roads tiles for E10 (CPU, no GPU quota)

SpaceNet 3 Roads (CC BY-SA 4.0), downloaded over anonymous HTTPS from the public bucket
`s3://spacenet-dataset/spacenet/SN3_roads/train/` (AOIs Khartoum, Shanghai, Las Vegas; PS-RGB and the
road label CSV only). Per image: 2-98 % stretch per band to 8 bits, resample to square 0.295 m pixels,
256 px tiles, tiles with > 5 % no-data dropped, lines (WKT_Pix) scaled and clipped like the image.
Outputs: `spacenet/images.tar`, `spacenet/tiles.csv`, `spacenet/provenance.csv` (S3 key, size, ETag),
`spacenet/overlays/<city>.png`. Code: dataset `{src}` (mode {mode}).""",
    ),
    (
        "code",
        """import glob, os, shutil, subprocess, sys, tarfile, time
INPUT = "/kaggle/input"
try:
    import tifffile
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tifffile"], check=True)
pkg = [p for p in glob.glob(f"{INPUT}/**/roadseg/__init__.py", recursive=True)
       if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), "VERSION"))]
assert len(pkg) == 1, pkg
SRC_ROOT = os.path.dirname(os.path.dirname(pkg[0]))
CODE_DIR = "/kaggle/working/code"
shutil.copytree(f"{SRC_ROOT}/roadseg", f"{CODE_DIR}/roadseg", dirs_exist_ok=True)
print("roadseg version:", open(f"{SRC_ROOT}/VERSION").read().strip(), "| cpus", os.cpu_count())
""",
    ),
    (
        "code",
        """OUT = "/kaggle/working/spacenet"
TMP = "/kaggle/tmp_spacenet"  # images outside /kaggle/working: only the tar is kept as output
env = {**os.environ, "PYTHONPATH": CODE_DIR}
t0 = time.time()
p = subprocess.Popen([sys.executable, "-m", "roadseg.spacenet", "--out", TMP, "--workers", str(os.cpu_count()),
                      "--aois", "AOI_5_Khartoum,AOI_4_Shanghai,AOI_2_Vegas"],
                     env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
assert p.wait() == 0, p.returncode
os.makedirs(OUT, exist_ok=True)
with tarfile.open(f"{OUT}/images.tar", "w") as tf:  # PNGs are already compressed
    tf.add(f"{TMP}/images", arcname="images")
for f in ("tiles.csv", "provenance.csv"):
    shutil.copy(f"{TMP}/{f}", OUT)
shutil.copytree(f"{TMP}/overlays", f"{OUT}/overlays", dirs_exist_ok=True)
print(f"done in {(time.time() - t0) / 60:.1f} min")
for f in sorted(os.listdir(OUT)):
    q = f"{OUT}/{f}"
    print(f, f"{os.path.getsize(q) / 2**20:.0f} MB" if os.path.isfile(q) else "")
""",
    ),
]
TIMING_CELLS = [
    (
        "markdown",
        """# HOTOSM road segmentation: timing benchmark (no real training)

~100 training iterations per configuration (no pretrained weights: same compute), inference speed and
the CPU cost of one validation on E04's saved probabilities (kernel `{probs_kernel}` attached), then
how many epochs fit in the GPU budget. Code: dataset `{src}`.""",
    ),
    (
        "code",
        """MODE = "{mode}"
CONFIGS = "{configs}"
ITERS = 100
WARMUP = 10
BATCH_SIZE = 16
WORKERS = 4
BUDGET_HOURS = 5.0""",
    ),
    CELLS[2],
    CELLS[3],
    CELLS[4],
    (
        "code",
        """# Pre-read the images (as the training notebook does), then run the benchmark.
import time
from concurrent.futures import ThreadPoolExecutor
def _read(path):
    with open(path, "rb") as fh:
        return len(fh.read())
t0 = time.time()
paths = [f"{DATA_DIR}/images/{n}" for n in os.listdir(f"{DATA_DIR}/images")]
with ThreadPoolExecutor(16) as ex:
    nbytes = sum(ex.map(_read, paths))
print(f"pre-read {len(paths)} images, {nbytes / 2**30:.2f} GiB in {time.time() - t0:.0f} s", flush=True)

val_probs = glob.glob(f"{INPUT}/**/val_probs.npz", recursive=True)
assert len(val_probs) == 1, val_probs
if "dinov3" in CONFIGS:  # architecture code only (no weights): needs timm >= 1.0.20
    import timm
    if "vit_large_patch16_dinov3" not in timm.list_models("*dinov3*"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0.20"], check=True)
    print("timm (benchmark subprocess):", subprocess.run([sys.executable, "-c", "import timm; print(timm.__version__)"],
                                                         capture_output=True, text=True).stdout.strip())
env = {**os.environ, "PYTHONPATH": CODE_DIR}
cmd = [sys.executable, "-m", "roadseg.bench", "--data-dir", DATA_DIR, "--train-csv", f"{DATA_DIR}/Train.csv",
       "--mosaic-csv", MOSAIC_CSV, "--val-probs", val_probs[0], "--configs", CONFIGS, "--iters", str(ITERS),
       "--warmup", str(WARMUP), "--batch-size", str(BATCH_SIZE), "--workers", str(WORKERS),
       "--budget-hours", str(BUDGET_HOURS), "--out", "/kaggle/working/bench.json"]
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
assert p.wait() == 0, p.returncode
""",
    ),
]
# DINOv2 runs go to their own kernel, so they never overwrite the ResNet run's best.pt (E04).
DINOV2_KERNEL = f"{OWNER}/hotosm-roadseg-dinov2"
CONVNEXT_KERNEL = f"{OWNER}/hotosm-roadseg-convnext"
PROBS_CELLS = [
    (
        "markdown",
        """# HOTOSM road segmentation: probabilities only (no training)

Loads `run/best.pt` from the output of the kernel `{train_kernel}` (attached as input) and, with the
current `roadseg` code (dataset `{src}`), writes `val_probs.npz` (fold of the checkpoint) and
`test_probs.npz` (float16, compressed) for offline tuning (`scripts/tune_offline.py`, E05), plus a
fresh `submission.csv`. Checks that validation F1 and the submission match the training run.""",
    ),
    (
        "code",
        """MODE = "{mode}"
WORKERS = 4
BATCH_SIZE = 32""",
    ),
    CELLS[2],
    CELLS[3],
    CELLS[4],
    (
        "code",
        """# Checkpoint and training-run artefacts from the attached kernel output.
import json
import pandas as pd
import torch
ckpts = glob.glob(f"{INPUT}/**/run/best.pt", recursive=True)
assert len(ckpts) == 1, ckpts
CKPT = ckpts[0]
RUN_DIR = os.path.dirname(CKPT)
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
print(CKPT, "| epoch", ck["epoch"], "| fold", ck["fold"], "| threshold", ck["threshold"],
      "| encoder", ck.get("encoder", "resnet34 (not stored)"), "| select_by", ck.get("select_by"))
hist = json.load(open(f"{RUN_DIR}/history.json"))
OLD_SUB = os.path.join(os.path.dirname(RUN_DIR), "submission.csv")
print("training best:", {k: hist["best"][k] for k in ("epoch", "threshold", "f1", "f1_test_mix")})
del ck
""",
    ),
    (
        "code",
        """# Validation probabilities: same fold and order as in training, via the predict CLI.
def run(cmd):
    env = {**os.environ, "PYTHONPATH": CODE_DIR}
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed with code {p.returncode}")

from roadseg.cv import load_folds, split
fold = hist["args"]["fold"]
_, val_ids = split(load_folds(MOSAIC_CSV), fold)
train_df = pd.read_csv(f"{DATA_DIR}/Train.csv", dtype={"metres_per_pixel": str}).set_index("ID")
VAL_CSV = "/kaggle/working/val_tiles.csv"
train_df.loc[val_ids, ["metres_per_pixel"]].reset_index().to_csv(VAL_CSV, index=False)
run([sys.executable, "-m", "roadseg.predict", "--data-dir", DATA_DIR, "--test-csv", VAL_CSV, "--checkpoint", CKPT,
     "--out", "/kaggle/working/val_lines.csv", "--workers", str(WORKERS), "--batch-size", str(BATCH_SIZE),
     "--save-probs", "/kaggle/working/val_probs.npz"])

# Check: scoring the saved probabilities reproduces the training run's validation F1.
from roadseg.predict import load_probs, load_truths, score_threshold, truths_for
v_ids, v_mpps, v_probs = load_probs("/kaggle/working/val_probs.npz")
assert v_ids == list(val_ids)
labels, _ = load_truths(f"{DATA_DIR}/Train.csv")
row = score_threshold(list(v_probs), truths_for(v_ids, labels), v_mpps, hist["best"]["threshold"], WORKERS)
print(f"val F1 now {row['f1']:.5f} mix {row['f1_test_mix']:.5f} | training run {hist['best']['f1']:.5f} "
      f"mix {hist['best']['f1_test_mix']:.5f} | diff {row['f1_test_mix'] - hist['best']['f1_test_mix']:+.5f}")
print("per city:", {k: round(v, 4) for k, v in row["f1_by_city"].items()})
del v_probs
""",
    ),
    (
        "code",
        """# Test probabilities and a fresh submission; compare with the training kernel's submission.
from roadseg.submission import check_submission
SUB = "/kaggle/working/submission.csv"
TEST_CSV = f"{DATA_DIR}/Test.csv"
run([sys.executable, "-m", "roadseg.predict", "--data-dir", DATA_DIR, "--test-csv", TEST_CSV, "--checkpoint", CKPT,
     "--out", SUB, "--workers", str(WORKERS), "--batch-size", str(BATCH_SIZE),
     "--save-probs", "/kaggle/working/test_probs.npz"])
test_ids = pd.read_csv(TEST_CSV)["ID"]
errors = check_submission(SUB, test_ids)
assert not errors, errors[:10]
new = pd.read_csv(SUB, keep_default_na=False).set_index("ID")
print(f"submission OK: {len(new)} rows, non-empty {(new.geometry != 'MULTILINESTRING EMPTY').mean():.1%}")
if os.path.exists(OLD_SUB):
    old = pd.read_csv(OLD_SUB, keep_default_na=False).set_index("ID").loc[new.index]
    print(f"identical geometry to the training kernel's submission: {(old.geometry == new.geometry).mean():.2%}")
for f in ("val_probs.npz", "test_probs.npz"):
    print(f, f"{os.path.getsize(f'/kaggle/working/{f}') / 2**20:.0f} MB")
""",
    ),
]

# Folds 1-4 (Pablo, 7 Dec): one kernel per encoder, folds run one after another with E07's settings
# (30 epochs, validation every 2 epochs + last, F1 only, checkpoint by F1, val/test probabilities per fold).
# Guard: before each fold, the time left in BUDGET_HOURS is shared among the folds still to run and passed
# as --max-hours, so after fold 1's epoch 4 the run stops if 4 x its projection exceeds the budget.
FOLDS_MODES = {
    "folds_resnet34": {"ENCODER": "resnet34", "BUDGET_HOURS": 5.0, "ENCODER_LR_MULT": 1.0},
    "folds_convnext": {"ENCODER": "convnext_small", "BUDGET_HOURS": 8.0, "ENCODER_LR_MULT": 1.0},
    # DINOv2 folds (Pablo, 7 Dec, after E06 was adopted): E06 v5 settings, 448 px, encoder lr x 0.1.
    "folds_dinov2": {"ENCODER": "dinov2_vits14", "BUDGET_HOURS": 9.0, "ENCODER_LR_MULT": 0.1},
    # E12 folds (Pablo, 10 Dec, if E12 passes its rule): DINOv3 ViT-L/16 SAT at 256 px, encoder lr x 0.1, 14 epochs
    # (E12's best epoch was 14 of 20: ~30 % less GPU), two kernels in parallel, two folds each (~1.6 h per fold).
    "folds_dinov3_a": {
        "ENCODER": "dinov3_vitl16_sat",
        "BUDGET_HOURS": 4.0,
        "ENCODER_LR_MULT": 0.1,
        "FOLDS": [1, 2],
        "EPOCHS": 14,
        "VIT_INPUT": 256,
    },
    "folds_dinov3_b": {
        "ENCODER": "dinov3_vitl16_sat",
        "BUDGET_HOURS": 4.0,
        "ENCODER_LR_MULT": 0.1,
        "FOLDS": [3, 4],
        "EPOCHS": 14,
        "VIT_INPUT": 256,
    },
}
_FOLDS_DEFAULTS = {"FOLDS": [1, 2, 3, 4], "EPOCHS": 30, "VIT_INPUT": 448}
FOLDS_MODES = {k: {**_FOLDS_DEFAULTS, **v} for k, v in FOLDS_MODES.items()}
FOLDS_KERNELS = {m: f"{OWNER}/hotosm-roadseg-{m.replace('_', '-')}" for m in FOLDS_MODES}
FOLDS_CELLS = [
    (
        "markdown",
        """# HOTOSM road segmentation: folds 1-4 ({ENCODER})

Same settings as the fold-0 run: {EPOCHS} epochs, validation every 2 epochs and the last (F1 only; APLS/TOPO
offline), checkpoint by F1, float16 validation and test probabilities saved per fold in
`/kaggle/working/fold<k>/`. Folds run one after another; the time budget ({BUDGET_HOURS} h) is shared
among the folds still to run and enforced by the training guard after epoch 4. Code: dataset `{src}`.""",
    ),
    (
        "code",
        """MODE = "{mode}"
FOLDS = {FOLDS}
ENCODER = "{ENCODER}"
BUDGET_HOURS = {BUDGET_HOURS}  # whole kernel, all folds; each fold gets (time left) / (folds left)
EPOCHS = {EPOCHS}
EVAL_EVERY = 2
SELECT_BY = "f1"
ENCODER_LR_MULT = {ENCODER_LR_MULT}  # encoder lr = LR * this (0.1 for DINOv2, as E06)
VIT_INPUT = {VIT_INPUT}  # ViT encoders only (E06 DINOv2: 448; E12 DINOv3: 256)
BATCH_SIZE = 16
LR = 0.0003
WORKERS = 4
SEED = 42""",
    ),
    CELLS[2],
    CELLS[3],
    CELLS[4],
    CELLS[5],
    (
        "code",
        """# The folds are computed at run time by scikit-learn's StratifiedGroupKFold, whose assignment depends on
# the sklearn version (local 1.9.1 gives 1449 validation tiles in fold 0). Stop at once unless this image
# reproduces the partition used by E04 / E07 (fold 0 = 1470 tiles), so folds 1-4 complement that fold 0.
import sklearn
EXPECTED = {0: 1470, 1: 1370, 2: 1355, 3: 1589, 4: 1462}  # Kaggle, E04 / E07 logs
sizes = folds["fold"].value_counts().sort_index().to_dict()
print("sklearn", sklearn.__version__, "| validation tiles per fold:", sizes)
assert sizes == EXPECTED, f"fold partition differs from E04/E07: {sizes}"
""",
    ),
    (
        "code",
        """# Train and predict each fold in turn. A fold stopped by the guard (or failing) ends the loop;
# folds already finished keep their outputs.
import json, time
from concurrent.futures import ThreadPoolExecutor
def run(cmd):
    env = {**os.environ, "PYTHONPATH": CODE_DIR}
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed with code {p.returncode}")

def _read(path):
    with open(path, "rb") as fh:
        return len(fh.read())
t0 = time.time()
paths = [f"{DATA_DIR}/images/{n}" for n in os.listdir(f"{DATA_DIR}/images")]
with ThreadPoolExecutor(16) as ex:
    nbytes = sum(ex.map(_read, paths))
print(f"pre-read {len(paths)} images, {nbytes / 2**30:.2f} GiB in {time.time() - t0:.0f} s", flush=True)

T_START = time.time()
done = []
for i, fold in enumerate(FOLDS):
    left_h = BUDGET_HOURS - (time.time() - T_START) / 3600
    share_h = left_h / (len(FOLDS) - i)
    print(f"\\n===== FOLD {fold}: {left_h:.2f} h of budget left, --max-hours {share_h:.2f} =====", flush=True)
    FD = f"/kaggle/working/fold{fold}"
    os.makedirs(FD, exist_ok=True)
    try:
        run([sys.executable, "-m", "roadseg.train", "--data-dir", DATA_DIR, "--train-csv", f"{DATA_DIR}/Train.csv",
             "--mosaic-csv", MOSAIC_CSV, "--fold", str(fold), "--epochs", str(EPOCHS),
             "--batch-size", str(BATCH_SIZE), "--lr", str(LR), "--workers", str(WORKERS), "--seed", str(SEED),
             "--select-by", SELECT_BY, "--out", f"{FD}/run", "--encoder", ENCODER,
             "--encoder-lr-mult", str(ENCODER_LR_MULT), "--max-hours", f"{share_h:.3f}",
             "--vit-input", str(VIT_INPUT), "--eval-every", str(EVAL_EVERY), "--no-topology-report",
             "--save-val-probs", f"{FD}/val_probs.npz"])
        run([sys.executable, "-m", "roadseg.predict", "--data-dir", DATA_DIR, "--test-csv", f"{DATA_DIR}/Test.csv",
             "--checkpoint", f"{FD}/run/best.pt", "--out", f"{FD}/test_lines.csv", "--workers", str(WORKERS),
             "--save-probs", f"{FD}/test_probs.npz"])
    except RuntimeError as e:
        print(f"FOLD {fold} STOPPED or failed ({e}); folds after it are not run.", flush=True)
        break
    if os.path.exists(f"{FD}/run/last.pt"):
        os.remove(f"{FD}/run/last.pt")  # keep best.pt only: outputs stay small
    best = json.load(open(f"{FD}/run/history.json"))["best"]
    done.append({"fold": fold, "epoch": best["epoch"], "thr": best["threshold"], "f1_mix": best["f1_test_mix"],
                 **{f"f1_{k}": v for k, v in best["f1_by_city"].items()},
                 "hours": (time.time() - T_START) / 3600})
    print(f"FOLD {fold} done: {done[-1]}", flush=True)

import pandas as pd
print(f"\\nfolds finished: {[d['fold'] for d in done]} | total {(time.time() - T_START) / 3600:.2f} h")
if done:
    display(pd.DataFrame(done).round(4))
for d in done:
    for f in ("val_probs.npz", "test_probs.npz"):
        path = f"/kaggle/working/fold{d['fold']}/{f}"
        print(path, f"{os.path.getsize(path) / 2**20:.0f} MB")
""",
    ),
]

# TTA (Pablo, 8 Dec): 8-way dihedral TTA for the 15 fold models, two kernels in parallel. Each source kernel is
# pinned to the exact version that produced the evaluated run; `roadseg.tta` checks encoder, fold and epoch of
# every checkpoint and that it reproduces the validation probabilities its run saved.
# (encoder, fold, best epoch, kernel slug, checkpoint path, kernel slug of saved val probs, val probs path)
TTA_SOURCES = {
    "hotosm-roadseg-train": 2,
    "hotosm-roadseg-probs": 1,
    "hotosm-roadseg-dinov2": 5,
    "hotosm-roadseg-convnext": 1,
    "hotosm-roadseg-folds-resnet34": 2,
    "hotosm-roadseg-folds-convnext": 1,
    "hotosm-roadseg-folds-dinov2": 1,
    "hotosm-roadseg-e10": 1,
    "hotosm-roadseg-e11": 2,  # E11 v1 was stopped by the guard; v2 is the evaluated run
    "hotosm-roadseg-e12-b": 1,  # E12 (DINOv3 ViT-L/16 SAT), best epoch 14
}
_FOLD_EPOCHS = {"resnet34": (20, 22, 26, 28), "convnext_small": (22, 18, 24, 22), "dinov2_vits14": (20, 26, 24, 26)}
_FOLDS_SLUG = {
    "resnet34": "hotosm-roadseg-folds-resnet34",
    "convnext_small": "hotosm-roadseg-folds-convnext",
    "dinov2_vits14": "hotosm-roadseg-folds-dinov2",
}
_FOLD0 = {  # fold 0 = E04 / E07 / E06; E04's validation probabilities come from the probs kernel
    "resnet34": (22, "hotosm-roadseg-train", "run/best.pt", "hotosm-roadseg-probs", "val_probs.npz"),
    "convnext_small": (26, "hotosm-roadseg-convnext", "run/best.pt", "hotosm-roadseg-convnext", "val_probs.npz"),
    "dinov2_vits14": (22, "hotosm-roadseg-dinov2", "run/best.pt", "hotosm-roadseg-dinov2", "val_probs.npz"),
}


def tta_models(encoders) -> list[tuple]:
    """Encoder names expand to its 5 fold models; a tuple is one explicit model row (same layout)."""
    rows = []
    for enc in encoders:
        if isinstance(enc, tuple):
            rows.append(enc)
            continue
        rows.append((enc, 0) + _FOLD0[enc])
        for k, ep in zip((1, 2, 3, 4), _FOLD_EPOCHS[enc]):
            rows.append(
                (enc, k, ep, _FOLDS_SLUG[enc], f"fold{k}/run/best.pt", _FOLDS_SLUG[enc], f"fold{k}/val_probs.npz")
            )
    return rows


TTA_MODES = {
    "tta_dinov2": ("dinov2_vits14",),
    "tta_rc": ("resnet34", "convnext_small"),
    "tta_dinov2_b": ("dinov2_vits14",),  # -b: same notebook, new kernel (v1 stuck in the queue, 8 Dec)
    # Pablo, 9 Dec: fold-0 TTA of E10 (DINOv2 + SpaceNet, best epoch 24) and E11 (ResNet-34 input x2, epoch 22)
    "tta_e10_e11": (
        ("dinov2_vits14", 0, 24, "hotosm-roadseg-e10", "run/best.pt", "hotosm-roadseg-e10", "val_probs.npz"),
        ("resnet34", 0, 22, "hotosm-roadseg-e11", "run/best.pt", "hotosm-roadseg-e11", "val_probs.npz"),
    ),
    # Pablo, 10 Dec: fold-0 TTA of E12 (DINOv3 ViT-L/16 SAT-493M, best epoch 14) for its V1 rule
    "tta_e12": (
        ("dinov3_vitl16_sat", 0, 14, "hotosm-roadseg-e12-b", "run/best.pt", "hotosm-roadseg-e12-b", "val_probs.npz"),
    ),
}
TTA_KERNELS = {m: f"{OWNER}/hotosm-roadseg-{m.replace('_', '-')}" for m in TTA_MODES}
TTA_CELLS = [
    (
        "markdown",
        """# HOTOSM road segmentation: 8-way TTA ({mode})

No training. Loads the fold models' `best.pt` from the attached kernel outputs (each pinned to the version
of the evaluated run), checks encoder / fold / epoch and that each checkpoint reproduces the validation
probabilities its training run saved, then predicts validation (that fold) and test with 8-way dihedral
TTA. Outputs: `tta/<encoder>_fold<k>_val_tta.npz` and `tta/<encoder>_test_tta.npz` (mean of 5 folds).
Code: dataset `{src}`.""",
    ),
    (
        "code",
        """MODE = "{mode}"
MODELS = {models}
ENCODER = " ".join(m[0] for m in MODELS)  # read by the dependencies cell (timm >= 1.0.20 for DINOv3)
WORKERS = 4
BATCH_SIZE = 32""",
    ),
    CELLS[2],
    CELLS[3],
    CELLS[4],
    (
        "code",
        """# Find each source kernel by an exact path component (hotosm-roadseg-dinov2 is a substring of
# hotosm-roadseg-folds-dinov2), then run roadseg.tta with every model's expected encoder, fold and epoch.
def source_root(slug):
    roots = sorted({p.split(f"/{slug}/")[0] + f"/{slug}" for p in glob.glob(f"{INPUT}/**/{slug}/**", recursive=True)})
    assert len(roots) == 1, (slug, roots)
    return roots[0]

specs = []
for enc, fold, epoch, ck_slug, ck_rel, val_slug, val_rel in MODELS:
    ck, val = f"{source_root(ck_slug)}/{ck_rel}", f"{source_root(val_slug)}/{val_rel}"
    assert os.path.exists(ck) and os.path.exists(val), (ck, val)
    specs += ["--model", f"{enc}:{fold}:{epoch}:{ck}:{val}"]
    print("expected", enc, "fold", fold, "epoch", epoch, "|", ck, "|", val)

def run(cmd):
    env = {**os.environ, "PYTHONPATH": CODE_DIR}
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"command failed with code {p.returncode}")

import time
T0 = time.time()
run([sys.executable, "-m", "roadseg.tta", "--data-dir", DATA_DIR, "--test-csv", f"{DATA_DIR}/Test.csv",
     "--out", "/kaggle/working/tta", "--batch-size", str(BATCH_SIZE), "--workers", str(WORKERS)] + specs)
print(f"TTA finished in {(time.time() - T0) / 3600:.2f} h")
for f in sorted(os.listdir("/kaggle/working/tta")):
    print(f, f"{os.path.getsize('/kaggle/working/tta/' + f) / 2**20:.0f} MB")
""",
    ),
]


def build(mode: str) -> dict:
    if mode == "probs":
        params, cell_list = {"mode": mode, "src": SRC_DATASET, "train_kernel": TRAIN_KERNEL}, PROBS_CELLS
    elif mode in TIMING_CONFIGS:
        params = {"mode": mode, "src": SRC_DATASET, "probs_kernel": PROBS_KERNEL, "configs": TIMING_CONFIGS[mode]}
        cell_list = TIMING_CELLS
    elif mode in FOLDS_MODES:
        params, cell_list = {**FOLDS_MODES[mode], "mode": mode, "src": SRC_DATASET}, FOLDS_CELLS
    elif mode == "spacenet_prep":
        params, cell_list = {"mode": mode, "src": SRC_DATASET}, SPACENET_CELLS
    elif mode in TTA_MODES:
        params = {"mode": mode, "src": SRC_DATASET, "models": repr(tta_models(TTA_MODES[mode]))}
        cell_list = TTA_CELLS
    else:
        params, cell_list = {**MODES[mode], "mode": mode, "src": SRC_DATASET}, CELLS
    cells = []
    for kind, text in cell_list:
        src = text.format(**params) if kind == "markdown" or "{mode}" in text else text
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=sorted(MODES)
        + ["probs", "timing", "timing_dinov3", "timing_dinov2_large"]
        + sorted(FOLDS_MODES)
        + sorted(TTA_MODES)
        + ["spacenet_prep"],
        default="smoke",
        help="probs: no training, probabilities from the train kernel's best.pt",
    )
    a = ap.parse_args()
    probs = a.mode == "probs"
    if probs:
        out, code_file, kernel = os.path.join(HERE, "notebook_probs"), "hotosm_probs.ipynb", PROBS_KERNEL
    elif a.mode == "timing":
        out, code_file, kernel = os.path.join(HERE, "notebook_timing"), "hotosm_timing.ipynb", TIMING_KERNEL
    elif a.mode == "timing_dinov3":
        out, code_file, kernel = (
            os.path.join(HERE, "notebook_timing_dinov3"),
            "hotosm_timing.ipynb",
            TIMING_DINOV3_KERNEL,
        )
    elif a.mode == "timing_dinov2_large":
        out, code_file, kernel = (
            os.path.join(HERE, "notebook_timing_dinov2_large"),
            "hotosm_timing.ipynb",
            TIMING_DINOV2_LARGE_KERNEL,
        )
    elif a.mode == "orient":
        out, code_file, kernel = os.path.join(HERE, "notebook_orient"), "hotosm_train.ipynb", ORIENT_KERNEL
    elif a.mode == "convnext":
        out, code_file, kernel = os.path.join(HERE, "notebook_convnext"), "hotosm_train.ipynb", CONVNEXT_KERNEL
    elif a.mode in FOLDS_MODES:
        out, code_file, kernel = os.path.join(HERE, f"notebook_{a.mode}"), "hotosm_folds.ipynb", FOLDS_KERNELS[a.mode]
    elif a.mode == "spacenet_prep":
        out, code_file, kernel = os.path.join(HERE, "notebook_spacenet"), "hotosm_spacenet.ipynb", SPACENET_KERNEL
    elif a.mode == "e10":
        out, code_file, kernel = os.path.join(HERE, "notebook_e10"), "hotosm_train.ipynb", E10_KERNEL
    elif a.mode == "e11":
        out, code_file, kernel = os.path.join(HERE, "notebook_e11"), "hotosm_train.ipynb", E11_KERNEL
    elif a.mode == "e12":
        out, code_file, kernel = os.path.join(HERE, "notebook_e12"), "hotosm_train.ipynb", E12_KERNEL
    elif a.mode in EXP_KERNELS:
        out, code_file, kernel = os.path.join(HERE, f"notebook_{a.mode}"), "hotosm_train.ipynb", EXP_KERNELS[a.mode]
    elif a.mode == "e12_b":
        out, code_file, kernel = os.path.join(HERE, "notebook_e12_b"), "hotosm_train.ipynb", E12B_KERNEL
    elif a.mode in TTA_MODES:
        out, code_file, kernel = os.path.join(HERE, f"notebook_{a.mode}"), "hotosm_tta.ipynb", TTA_KERNELS[a.mode]
    elif a.mode == "dinov2":
        out, code_file, kernel = os.path.join(HERE, "notebook_dinov2"), "hotosm_train.ipynb", DINOV2_KERNEL
    else:
        out, code_file, kernel = os.path.join(HERE, "notebook"), "hotosm_train.ipynb", TRAIN_KERNEL
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, code_file), "w") as f:
        json.dump(build(a.mode), f, indent=1)
    meta = {
        "id": kernel,
        "title": kernel.split("/")[1],
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": DATASETS,
        "competition_sources": [],
        "kernel_sources": [TRAIN_KERNEL] if probs else [PROBS_KERNEL] if a.mode in TIMING_CONFIGS else [],
    }
    if a.mode == "spacenet_prep":  # CPU only: no GPU quota; Internet for the S3 download
        meta["enable_gpu"] = False
        meta["dataset_sources"] = [SRC_DATASET]
    if a.mode == "e10":
        meta["kernel_sources"] = [f"{SPACENET_KERNEL}/{SPACENET_VERSION}"]
    if a.mode in TTA_MODES:  # pinned versions of exactly the kernels this mode reads
        slugs = sorted({m[3] for m in tta_models(TTA_MODES[a.mode])} | {m[5] for m in tta_models(TTA_MODES[a.mode])})
        meta["kernel_sources"] = [f"{OWNER}/{s}/{TTA_SOURCES[s]}" for s in slugs]
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {out}/{code_file} ({a.mode}) and kernel-metadata.json")


if __name__ == "__main__":
    main()
