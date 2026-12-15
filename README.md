# Road centreline extraction from aerial imagery — HOTOSM African Highway Segmentation (Zindi, 2026)

[![tests](https://github.com/jpsicilia/hotosm-road-extraction/actions/workflows/tests.yml/badge.svg)](https://github.com/jpsicilia/hotosm-road-extraction/actions/workflows/tests.yml)

My solution to the [HOTOSM African Highway Segmentation](https://zindi.world/competitions/hotosm-african-highway-segmentation)
challenge on Zindi: given a 256 × 256 px aerial tile (≈ 0.3 m/px) from Freetown, Nairobi or Stellenbosch,
predict the road **centrelines** as vector polylines.

This README is a summary. The full experiment log, with every hypothesis, the criterion fixed before each run,
the result and the decision (including the many experiments that failed), is in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Result

| | Score |
| --- | --- |
| Private leaderboard (final) | **0.53698**, rank **186** |
| Public leaderboard (same submission) | 0.56726 |
| Submissions made | 14 (all listed in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#5-submissions) and [`results/submissions.csv`](results/submissions.csv)) |

The ranking is subject to Zindi's review until 3 January 2027.

Public score over time: **0.187 → 0.504 → 0.520 → 0.536 → 0.554 → 0.560 → 0.567**
(starter → own U-Net at the right threshold → ensembles → test-time augmentation → empty-tile rule → final
submission; see [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#5-submissions)).

### Final submissions

Two submissions were selected for the private leaderboard. `sub_k` gave the official result.

| | `sub_k` (official result) | `sub_i` |
| --- | --- | --- |
| Zindi ID | `sz91JxUe` | `tghXDpfX` |
| Models, 5 folds each, with 8-way TTA | ResNet-34, ConvNeXt-S, DINOv2 ViT-S/14 | ResNet-34, ConvNeXt-S, DINOv2 ViT-S/14 |
| Extra models, fold 0 only | E12: DINOv3 ViT-L/16 SAT-493M, **without** TTA | E10: DINOv2 + SpaceNet 3, and E11: ResNet-34 with the input ×2, with TTA |
| Public score | 0.56726 | 0.56038 |
| Private score | **0.53698** | 0.53277 |
| Settings | [`configs/sub_k.yaml`](configs/sub_k.yaml) | [`configs/sub_i.yaml`](configs/sub_i.yaml) |
| SHA-256 of the CSV | `ac4ed330f89a43e64addc2b5b691bccf79de6cd8ccfddf92211167efde91ae08` | `ae70172d344dfec29a1c37f1234fafc0a74b03a7dedbc4c2f9bf2f105bd174e7` |

Both average their models with equal weights and use the same threshold (0.15) and empty-tile rule (0.4). Both files
can be [rebuilt byte for byte](#rebuild-a-submission) from the saved probabilities. **DINOv3, used in `sub_k`, was
declared late on the competition forum**: see [External data and weights](#external-data-and-weights).

This solution did not reach the top of the leaderboard (see
[Comparison with top solutions](#comparison-with-top-solutions-and-lessons-learned)). Its value is in a clean,
leak-free pipeline, a validated local metric and an honest record of what worked and what did not.

## Installation

Linux, with Python 3.13 (the version used on Kaggle and in CI). No GPU is needed for the tests or the example.

```bash
git clone https://github.com/jpsicilia/hotosm-road-extraction.git && cd hotosm-road-extraction
python3.13 -m venv .venv
make install        # the package and the versions recorded on Kaggle
make test           # 138 tests, 2-3 minutes; 12 need the competition data and are skipped without it
```

## Minimal example

No data or weights needed: two road lines become the band mask the models learn, the vectoriser turns it back into
lines, and the metric compares them with the original. Run it with `.venv/bin/python`.

```python
from roadseg.geometry import band_mask, parse_wkt
from roadseg.metric import tile_counts
from roadseg.vectorize import to_wkt, vectorize

truth = parse_wkt("MULTILINESTRING ((0 80, 256 90), (120 84.7, 130 256))")
pred = vectorize(band_mask(truth))
print(to_wkt(pred))
print(f"F1 = {tile_counts(pred, truth, mpp=0.2953).f1:.3f}")  # F1 = 1.000
```

## The task and the metric

- **Input:** RGB tiles of 256 × 256 px. Train: 7,246 tiles with labels; test: 4,548 tiles.
- **Output:** one WKT `MULTILINESTRING` per tile in pixel coordinates (or `MULTILINESTRING EMPTY`).
- **Official metric:** `0.5 · F1 + 0.3 · APLS + 0.2 · TOPO`
  - **F1:** buffered centreline F1 (micro over line lengths, 1 m buffer: about 3.4 px).
  - **APLS:** path-length similarity of the road graph (connectivity).
  - **TOPO:** topology score.

  The APLS and TOPO parameters were never published, so locally they are approximations (`src/roadseg/metric.py`).
- **Labels** are OpenStreetMap lines clipped to the tile. They are incomplete (many alleys unlabelled) and
  23.7 % of the train tiles contain no road at all.

## Approach

```mermaid
flowchart LR
    tile["RGB tile<br/>256 × 256 px"] --> tta["8-way TTA"]
    tta --> r["ResNet-34<br/>5 folds"]
    tta --> c["ConvNeXt-S<br/>5 folds"]
    tta --> d["DINOv2 ViT-S/14<br/>5 folds"]
    tile -- "no TTA" --> e12["E12: DINOv3 ViT-L/16<br/>fold 0"]
    tta --> e10["E10: DINOv2 + SpaceNet 3<br/>fold 0"]
    tta --> e11["E11: ResNet-34, input ×2<br/>fold 0"]
    r & c & d & e12 --> k["sub_k (official final)<br/>mean of 4 maps"]
    r & c & d & e10 & e11 --> i["sub_i (second final)<br/>mean of 5 maps"]
    k & i --> rule{"max probability<br/>below 0.4?"}
    rule -- yes --> empty["MULTILINESTRING EMPTY"]
    rule -- no --> thr["Threshold 0.15"]
    thr --> skel["Skeleton +<br/>sub-pixel centring"]
    skel --> lines["MULTILINESTRING"]
```

1. **EDA** (`scripts/eda_csv.py`).
   - `metres_per_pixel` identifies the city: the test set is 92 % Freetown.
   - The starter's 128 px round trip shifts lines by ~0.6 px, which matters with a 3.4 px buffer.
2. **Validation without leakage.** Neighbouring train tiles were stitched back into mosaics by matching the label
   lines that cross shared borders (`scripts/adjacency.py`: 3,452 tiles in 750 mosaics). Cross-validation is a
   5-fold `StratifiedGroupKFold` with mosaics as groups, so neighbouring tiles never fall on both sides of a split.
3. **Targets and vectorisation.**
   - The model learns 5 px bands drawn symmetrically around the label lines, at the native 256 px.
   - Its probabilities are thresholded and skeletonised, then each trace is re-centred to sub-pixel accuracy
     along its normal. In the round-trip test this is unbiased (+0.02 px vs −0.6 px for the starter).
   - Traces that meet at a junction share their refined end point, so the road graph stays connected.
4. **Models** (U-Net style segmentation, BCE + Dice, AdamW + one-cycle, fixed seeds):
   - ResNet-34 U-Net (torchvision ImageNet weights);
   - ConvNeXt-Small U-Net (ImageNet-22k → 1k);
   - DINOv2 ViT-S/14 at 448 px with a light decoder and shallow full-resolution CNN skips;
   - extra members trained on fold 0 only: DINOv3 ViT-L/16 SAT-493M (E12, in `sub_k`), DINOv2 with SpaceNet 3 tiles in
     each batch (E10) and ResNet-34 with the input ×2 (E11), both in `sub_i`.
5. **Ensemble.** 5 folds per encoder × 3 encoders, with **8-way dihedral test-time augmentation**, plus the extra
   members, averaged with equal weights. E12 passed its adoption criterion on fold 0. E10 and E11 did not pass theirs;
   `sub_i` includes them all the same, as a candidate submission. Weighted averages never beat equal weights by the required margin.
6. **Post-processing on the probability maps:**
   - pixel threshold 0.15, chosen on the out-of-fold predictions;
   - **empty-tile rule:** a tile whose maximum probability is below 0.4 is predicted empty.

   Gap closing, spur pruning, component filters, per-city thresholds and per-city shifts were all tested and
   rejected.

### The finding that mattered most: the local metric (V1)

My local metric initially **skipped** tiles where both the truth and the prediction are empty, because APLS and
TOPO are undefined there (V0). Scoring those tiles as perfect (V1) tracked the public
leaderboard much more closely:

| Submission | Local V0 | Local V1 | Public |
| --- | --- | --- | --- |
| g: 3 encoders × 5 folds + TTA, thr 0.15 | 0.5153 | 0.5589 | 0.5542 |
| f: same, thr 0.10 | 0.5124 | 0.5539 | 0.5540 |
| ResNet-34, thr 0.05 | 0.4775 | 0.5240 | 0.5045 |

V1 then predicted the effect of the empty-tile rule: **+0.0064 expected, +0.0054 observed** on the public
leaderboard. Under V0 the same rule looked marginal (+0.0027).

The lesson: a metric that does not reward correctly empty predictions undervalues everything that empties tiles,
and almost a quarter of the tiles are empty.

## Experiments at a glance

Each criterion was fixed **before** the run (usually "+0.003 over the current best on the local metric").

| ID | Idea | Outcome |
| --- | --- | --- |
| E00 | Official starter | Public 0.187 |
| E01 | Perfect masks through the starter vectoriser | Systematic −0.6 px shift → own sub-pixel vectoriser |
| E04 | ResNet-34 U-Net, 256 px, 30 epochs | First model; public 0.504 at threshold 0.05 |
| E05 | Threshold / post-processing tuning | Low threshold helps; post-processing ≤ +0.001, off |
| E06 | DINOv2 ViT-S/14, 448 px | **Adopted** (+0.020 over E04) |
| E07 | ConvNeXt-Small | Not better alone; **adopted** as ensemble member (+0.017) |
| — | 5 folds × 3 encoders, equal weights | **Adopted** |
| TTA | 8-way dihedral test-time augmentation | **Adopted** (public 0.554) |
| E09 | Multitask road-orientation head (Batra et al., 2019) | Rejected: F1 up, APLS down |
| E10 | SpaceNet 3 Roads as extra training data (31 % of each batch) | Rejected: no net gain |
| E11 | Input upscaled ×2 (512 px) | Rejected |
| — | E10 + E11 as extra ensemble members | Rejected (+0.002 < +0.003), but submitted as a candidate and part of `sub_i` |
| Diag. | Error breakdown by empty / non-empty tiles → V1 metric, max-probability rule | **Adopted** (public 0.560) |
| — | Vectorising stitched mosaics | Rejected (+0.001), and would need neighbouring test tiles |
| E13 | Empty-tile classifier on probability features | Rejected: the max probability alone is as good (AUC 0.940) |
| — | 1,680-config post-processing search, nested CV | Rejected (+0.00001): already at the optimum |
| — | Per-city threshold and line shift | Rejected (+0.0006) |
| E12 | DINOv3 ViT-L/16 pretrained on satellite imagery (SAT-493M) | **Passed** (+0.007 to +0.009 with TTA on fold 0), but folds 1–4, prepared for the quota refresh of 11 Dec, were never launched before the deadline. The fold-0 model is in `sub_k` |
| E14–E16 | Soft centre-line second head; no city weights; DINOv3 + ResNet-34 branch | Implemented and tested on CPU, not run |

## Comparison with top solutions and lessons learned

**What the top solutions did differently** (as disclosed on the competition forum by several high-ranking teams before the close):
- **Large backbones:** DINOv2-L, DINOv3 ViT-L SAT, EVA02-L and ConvNeXt-L.
- **Dedicated classifiers for empty tiles.**
- **Pretraining on SpaceNet.**

**What we did:**
- **Small backbones:** ResNet-34, ConvNeXt-S and DINOv2-S, trained on a single T4 per session, while Kaggle
  offers two.
- **One large model, too late:** our only large backbone, DINOv3 ViT-L SAT (E12), was tried three days before the
  close. It passed its rule (+0.007 to +0.009 on fold 0), but folds 1–4, prepared for the quota refresh of 11 Dec, were never launched before the deadline.
- **A miscalibrated local metric until day 10:** it ignored tiles that were correctly predicted empty, and was
  only corrected (V1) on 10 Dec.
- **SpaceNet as mixed-in data, not as pretraining:** used as 31 % of each batch (E10), it did not help.

**Public → private drop:**

| | Public → private |
| --- | --- |
| This solution | 0.56726 → 0.53698 (**−0.030**) |
| Top of the leaderboard | −0.001 to −0.039 |

Our drop is within the range of the top teams. This suggests the gap to the top is mainly model capacity rather
than overfitting to the public leaderboard.

**Lessons:**
- **Validate the local metric against the leaderboard early.** The V1 correction came on day 10, three days
  before the close. Under the old metric the empty-tile rule looked marginal, and so did any work on empty tiles,
  which is where the top teams invested (dedicated classifiers).
- **Spend the compute on capacity first.** The largest gains came from a stronger backbone (DINOv2-S, +0.020), from 5-fold
  ensembling across encoders and from TTA with a threshold re-tuned for it; DINOv3 ViT-L SAT added +0.007–0.009 on
  fold 0 on top of the ensemble but came too late for all folds. With a fixed weekly GPU quota, the order of experiments matters as much as their content:
  large backbones (and both T4s) should have come before smaller variations on the existing encoders
  (orientation head, input upscaling).
- **Fix the adoption criterion before the run.** It killed several "promising" ideas that were within noise
  (E10, E11, ensemble weights, post-processing), and kept the public leaderboard out of model selection.
- **Most of the score came from the model, not from post-processing.** After the threshold and the empty-tile
  rule, 1,680 post-processing configurations moved the score by +0.00001.
- **Leak-free CV with grouped mosaics** made the local scores believable: out-of-fold numbers and the public
  leaderboard moved together, and the public → private drop was in line with the top teams'.

## Compute budget

- All training ran on Kaggle notebooks: one NVIDIA Tesla T4 per session, 30 GPU-hours per week, at most two
  sessions at a time. The laptop used for development has no CUDA GPU, so local work was code, tests and CPU
  analysis of saved probabilities.
- Total GPU time: **≈ 32 h (estimate)**, from the Kaggle quota counter read after runs, over three quota
  windows: 3.14 h, 23.7 h, and 4.6 h + 0.25 h. Per-run times logged directly add up to ≥ 18 h. Details in
  [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#6-compute).

## Reproducing

The data is the competition data, not included here. Place `Train.csv`, `Test.csv` and `SampleSubmission.csv`
in `data/zindi/`, after the [installation](#installation).

```bash
# Train mosaics (CV groups) and EDA
.venv/bin/python scripts/adjacency.py --train data/zindi/Train.csv --test data/zindi/Test.csv --out data/derived
.venv/bin/python scripts/eda_csv.py --train data/zindi/Train.csv --test data/zindi/Test.csv \
    --sample data/zindi/SampleSubmission.csv --out data/derived
```

Training runs on Kaggle (see [`kaggle/README.md`](kaggle/README.md)).


**Before the first run, create your own Kaggle datasets.** The notebooks expect the competition data and this code as
Kaggle datasets in *your* account. The competition data is not redistributed, here or on Kaggle: download it from
Zindi and upload it yourself as **private** Kaggle datasets.

- **Data layout:** each data dataset must contain a folder named `zindi/` holding `images/` and the CSV files.
  The notebooks search `/kaggle/input/**/zindi/images`, merge every folder they find, and check that there are
  11,794 images plus `Train.csv` and `Test.csv`. One dataset with everything also works, as do two (train and
  test).
- **Names to change:**
  - `kaggle/make_notebook.py`:
    - `OWNER = "pablosicilia"` → your Kaggle username;
    - the slugs in `DATASETS` (`road-extrension-data-train`, `road-extension-data-test`) → your data datasets.
  - `kaggle/upload_src.sh`: the dataset id `pablosicilia/hotosm-roadseg-src` (three places) → `<you>/hotosm-roadseg-src`.

  Kernel names (`<OWNER>/hotosm-roadseg-<mode>`) follow `OWNER` automatically.
- **Generate the notebooks after the change:** they are not versioned; `make_notebook.py` writes them with your
  names. The TTA and ensemble modes read the outputs of earlier kernels (for example
  `hotosm-roadseg-folds-dinov2`), so run the training kernels first, under your account.

Then, for each run:

1. `bash kaggle/upload_src.sh` packages `src/roadseg` and the mosaic file as a private Kaggle dataset, tagged with
   the git commit.
2. `python kaggle/make_notebook.py --mode <mode>` writes a self-contained notebook and its `kernel-metadata.json`
   under `kaggle/notebook_<mode>/` (`kaggle/notebook/` for `smoke` and `full`). Main modes (all of them are listed
   in [`kaggle/README.md`](kaggle/README.md)):
   - `full` (ResNet-34 fold 0), `convnext`, `dinov2`;
   - `folds_resnet34`, `folds_convnext`, `folds_dinov2` (folds 1–4);
   - `tta_rc`, `tta_dinov2_b` (TTA for the 15 fold models);
   - `e12` (DINOv3).
3. Push it with `kaggle kernels push -p kaggle/notebook_<mode>`, then download its outputs.

   Every notebook checks the fold partition, logs the code version and saves validation and test probabilities.
   The TTA kernels verify that each checkpoint reproduces its saved validation probabilities.

Offline, on CPU, from the saved probabilities:

```bash
.venv/bin/python scripts/oof_probs.py --out oof.npz fold0.npz fold1.npz fold2.npz fold3.npz fold4.npz  # OOF
.venv/bin/python scripts/ensemble_probs.py --out ens.npz a.npz b.npz c.npz
.venv/bin/python scripts/diagnose_empty.py --probs ens.npz --out-dir outputs/diag   # V0/V1, tile groups, rules
.venv/bin/python scripts/submission_from_probs.py --probs test_ens.npz --threshold 0.15 \
    --empty-if-max-below 0.4 --out submission.csv
```

### Rebuild a submission

```bash
make submission                               # both finals, on CPU, about 1 minute each
make submission CONFIG=configs/sub_k.yaml     # only one
```

This averages the saved test probabilities, applies the threshold and the empty-tile rule, writes
`outputs/reproduced/<name>/submission.csv` and checks its SHA-256. The byte-for-byte match is verified with Python 3.13,
the version of the Kaggle image, and the versions in `requirements.txt`.
The settings are in [`configs/sub_k.yaml`](configs/sub_k.yaml) and [`configs/sub_i.yaml`](configs/sub_i.yaml).

**The probabilities are not in this repository** and are not published: they are six files of about 500 MB each, and
they stay in `outputs/`, which git ignores. To get them, run these kernels under your own Kaggle account, in this order:

1. Train the models: `full` and then `probs`, `convnext`, `dinov2`, `folds_resnet34`, `folds_convnext` and
   `folds_dinov2`. For the extra members, `e12_b` (`sub_k`), and
   `spacenet_prep`, then `e10`, and `e11` (`sub_i`).
2. In `kaggle/make_notebook.py`, set the kernel versions (`TTA_SOURCES`, `SPACENET_VERSION`) and the best epochs
   (`_FOLD0`, `_FOLD_EPOCHS`, `TTA_MODES`) to those of your runs: they are pinned to mine.
3. Run the test-time augmentation kernels and download these outputs:

   | Mode | Download to | Files |
   | --- | --- | --- |
   | `tta_rc` | `outputs/tta/rc/` | ResNet-34 and ConvNeXt-Small, mean of 5 folds |
   | `tta_dinov2_b` | `outputs/tta/dinov2/` | DINOv2, mean of 5 folds |
   | `tta_e10_e11` | `outputs/tta/e10_e11/` | E10 and E11, fold 0 |
   | `e12_b` (training, no TTA) | `outputs/e12/` | E12, fold 0 |

   ```bash
   kaggle kernels output <OWNER>/hotosm-roadseg-tta-rc -p outputs/tta/rc
   ```

`data/zindi/Test.csv` is also needed, for the tile IDs. If you train the models again, expect small differences in the
probabilities: the CSV is still written, but the SHA-256 check will probably fail.

Seeds are fixed (`--seed 42`). Note that the fold assignment depends on the scikit-learn version. The Kaggle
image used here gives validation folds of 1,470 / 1,370 / 1,355 / 1,589 / 1,462 tiles, and the fold kernels
assert that partition before training. The partition itself is in [`data/splits/folds.csv`](data/splits/README.md).

## Repository layout

```
src/roadseg/      the package
  config.py         constants (tile size, band width, city mix)
  geometry.py       WKT parsing, symmetric band masks, centre-line maps
  cv.py             grouped, stratified folds (D2)
  dataset.py        tiles, augmentations, city-weighted sampling
  model.py          U-Net ResNet-34 / ConvNeXt-S, DINOv2 / DINOv3 segmentation heads
  train.py          training loop, validation with the challenge F1, time guard
  predict.py        inference, threshold search, probability files
  tta.py            8-way TTA with checkpoint verification
  vectorize.py      skeletonisation, sub-pixel centring, optional post-processing
  metric.py         buffered F1 (as specified) and APPROXIMATE APLS / TOPO
  submission.py     writing and validating the submission CSV
  spacenet.py       SpaceNet 3 tile preparation (E10)
  bench.py          GPU timing benchmark
scripts/          main pipeline: EDA, mosaics, offline tuning, ensembles, diagnosis, submissions
  experiments/      one-off scripts for single experiments (E01, E13, joint and per-city tuning,
                    mosaic vectorisation, edge mosaics, label overlays)
tests/            pytest suite (CPU)
Makefile          install, lint, format, test, submission
configs/          the settings of a submission, one YAML file each
kaggle/           notebook generator and code upload script (notebooks are generated, not versioned)
  checks/           DINOv3 download check (no token, gating or licence acceptance)
docs/EXPERIMENTS.md   full experiment log
data/splits/      validation fold of every training tile (IDs only)
results/          the 14 submissions and their scores
```

## Licences and attribution

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **Competition data** (not redistributed here; get it from the
  [competition page](https://zindi.world/competitions/hotosm-african-highway-segmentation)):
  - Competition rules: the data is shared under **CC BY-SA 4.0**.
  - Original sources, as stated in the `ATTRIBUTION.txt` shipped with the data (HOTOSM fAIr-Guru highways):
    - imagery via OpenAerialMap and the Humanitarian OpenStreetMap Team, **CC BY 4.0**
      ([dataset card](https://huggingface.co/datasets/hotosm/fAIr-guru-td-highways));
    - road labels © OpenStreetMap contributors, **ODbL** ([copyright](https://www.openstreetmap.org/copyright)).

  The source dataset was only linked for attribution; it was never used for training or for test labels.

### External data and weights

| What | Used in | Licence | Declared on the forum |
| --- | --- | --- | --- |
| ResNet-34 ImageNet (torchvision) | both finals | BSD-3-Clause | 4 Dec 2026 |
| DINOv2 ViT-S/14 `vit_small_patch14_dinov2.lvd142m` | both finals | Apache 2.0 | 4 Dec 2026 |
| ConvNeXt-Small `convnext_small.fb_in22k_ft_in1k` (V1) | both finals | MIT (facebookresearch/ConvNeXt) | 6 Dec 2026 |
| SpaceNet 3 Roads: Khartoum, Shanghai, Las Vegas (external data) | E10, in `sub_i` | CC BY-SA 4.0 | 8 Dec 2026 |
| DINOv3 ViT-L/16 SAT-493M `vit_large_patch16_dinov3.sat493m` | E12, in `sub_k` | DINOv3 License (Meta) | **15 Dec 2026 (late, after use)** |

- The declarations are in the forum thread 'Pretrained model disclosure (Pablo_Sicilia)'. **DINOv3 was declared late:**
  E12 was trained on 10 Dec and is part of `sub_k`, the official result, but the declaration was posted on 15 Dec, after
  the competition had closed (13 Dec). Earlier versions of this repository gave 10 Dec as its date; that was wrong.
- All the weights can be downloaded without accepting a licence. For DINOv3 this was checked for the timm copy: see
  `kaggle/checks/dinov3_download_check.ipynb`.
- As the DINOv3 License requires for published results: this work uses DINOv3, by Meta AI. Its weights are not
  redistributed here.

## How to cite

```bibtex
@software{perez_cicilia_2026_hotosm_road_extraction,
  author  = {Pérez Cicilia, José Pablo},
  title   = {Road centreline extraction from aerial imagery: {HOTOSM} {African} {Highway} {Segmentation} ({Zindi}, 2026)},
  year    = {2026},
  version = {1.0.0},
  license = {MIT},
  url     = {https://github.com/jpsicilia/hotosm-road-extraction}
}
```

The same metadata is in [`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button reads it.

## Acknowledgements

The code was developed with the help of Claude Code (Anthropic) as a programming assistant. The research decisions
were mine: what to test, the adoption criterion fixed before each experiment, and which submissions to make.

Thanks to HOTOSM and Zindi for the challenge, and to the OpenStreetMap and OpenAerialMap communities for the data.
