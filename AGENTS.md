# AGENTS.md

Guidance for coding assistants (and people) working on this repository.

## What this project is

Road centreline extraction from 256 × 256 px aerial tiles (Freetown, Nairobi, Stellenbosch): a segmentation model
predicts a road band, and a vectoriser turns it into polylines. It is the code of a finished entry to the HOTOSM
African Highway Segmentation challenge (Zindi, 2026). `README.md` is the overview; `docs/EXPERIMENTS.md` is the full
record of decisions, experiments and submissions.

## Working principles

- Make the smallest change that solves the task.
- Match the existing style: plain functions, short docstrings that say why, type hints on public functions.
- Do not refactor, rename or "improve" anything that was not asked for. Mention it instead.
- Label claims as **Fact** (measured or sourced), **Estimate**, **Inference** or **Hypothesis**. Never present an
  unverified number as a fact. If something cannot be verified, ask Pablo.
- Do not install, upgrade or remove packages without asking.
- Code, comments, docs and commits in English.

## Environment and commands

Python 3.13 in `.venv/`, the version of the Kaggle image and of CI. `requirements.txt` pins the versions recorded on
Kaggle and says which ones are unverified. The development machine has no CUDA: local work is code, tests and
CPU analysis.

```bash
python3.13 -m venv .venv
make install                                       # the package in editable mode, with the development tools
.venv/bin/pre-commit install                       # optional: run the hooks on every commit

make test                                          # all the tests (2-3 minutes on CPU)
make test-one TEST=tests/test_vectorize.py::test_round_trip_synthetic_lines

make lint                                          # what CI checks
make format                                        # fix and format
.venv/bin/pre-commit run --all-files               # ruff, codespell and nbstripout
```

Training runs on Kaggle only (one T4 per session, at most 2 GPU sessions at once); see `kaggle/README.md`.

- Wait for local background jobs by PID (`wait $pid` or `while kill -0 $pid`), never with a `pgrep -f` pattern that
  also matches the waiting command.
- Validation during training starts at epoch 4 by default (`--first-eval-epoch`): the first validation is slow.

## What makes CI fail

`.github/workflows/tests.yml` runs on every push and pull request. It fails if:

- any test fails. CI has no `data/` or `outputs/`: a test that needs real data must call `require(path)` from
  `tests/conftest.py`, which skips it when the file is missing;
- `ruff check .` reports anything (rules E4, E7, E9 and F, set in `pyproject.toml`);
- `ruff format --check .` would change a file.

codespell and nbstripout run in pre-commit only, not in CI.

`tests/test_regression.py` compares the vectoriser and the metric with stored reference values. If it fails, assume a bug
first. Never regenerate the reference just to make it pass: explain the difference and ask. The command is in its
docstring.

Tests never download anything: build models with `pretrained=False` and use small synthetic tiles.

## Architecture

Data flow: tile → `dataset` → `model` → probability map → threshold → `vectorize` → `submission`, scored by `metric`.

| Module in `src/roadseg/` | What it does |
| --- | --- |
| `config.py` | Constants: tile size, band width, city of each `metres_per_pixel`, city mix, seed |
| `geometry.py` | WKT parsing; symmetric band masks, centre-line and orientation maps |
| `cv.py` | Grouped, stratified folds |
| `dataset.py` | Tiles, augmentations, city-weighted and mixed-batch sampling |
| `model.py` | Encoders, decoders, optional heads, loss |
| `train.py` | Training loop, validation with the challenge F1, time guard |
| `predict.py` | Inference, probability files, per-tile scoring and aggregation, threshold search |
| `tta.py` | 8-way TTA of saved checkpoints, after checking that they reproduce their saved probabilities |
| `vectorize.py` | Skeleton, sub-pixel centring, optional post-processing, WKT output |
| `metric.py` | Buffered F1, approximate APLS and TOPO, systematic-shift estimator |
| `submission.py` | Writes and validates the submission CSV |
| `spacenet.py` | SpaceNet 3 tile preparation (E10) |
| `bench.py` | GPU timing benchmark |

Where to add things:

- **An encoder:** `model.py`. Add its name to `ENCODERS` (and to `VIT_ENCODERS` if it is a ViT) and a branch in
  `_build_base`; the `--encoder` option of `train.py` reads `ENCODERS`. Add a run mode to `MODES` in
  `kaggle/make_notebook.py` and a shape test with `pretrained=False`.
- **A metric:** `metric.py`, as a function of one tile (`pred, truth, mpp`). Then compute it in `_score_tile` and
  aggregate it in `summarise_tiles` (`predict.py`). `scripts/diagnose_empty.py` scores tiles on its own, so it needs
  the same change.
- **A post-processing step:** on lines, in `postprocess_lines` (`vectorize.py`), off by default and in metres; pass
  the option through `vectorize_many` (`predict.py`). A rule on whole tiles, such as the empty-tile rule, goes in
  `scripts/submission_from_probs.py`.

Outside the package:

- `scripts/`: the main pipeline. EDA (`eda_csv.py`), train mosaics (`adjacency.py`), offline tuning and diagnosis
  (`tune_offline.py`, `diagnose_empty.py`), ensembles (`ensemble_probs.py`, `oof_probs.py`, `weight_search.py`) and
  submissions (`submission_from_probs.py`; `reproduce_submission.py` rebuilds one from a file in `configs/`).
- `scripts/experiments/`: one-off experiment scripts. They compute `ROOT` three levels up and import `diagnose_empty`
  from `scripts/`.
- `kaggle/make_notebook.py --mode <mode>` generates one notebook per run into `kaggle/notebook*/` (not versioned);
  `kaggle/upload_src.sh` uploads the code as a private dataset tagged with the git commit.

### Geometry facts the code relies on

- Pixel coordinates have (0, 0) at the top-left corner of the tile, so a pixel centre is at i + 0.5. Labels are OSM
  polylines clipped to the tile. 1 m ≈ 3.4 px (4.0 px in Stellenbosch).
- `metres_per_pixel` identifies the city (strong inference): Freetown 0.2953/0.2954, Nairobi 0.2985, Stellenbosch
  0.2477/0.2478.
  Test mix used for weighting: Freetown 92.0 %, Nairobi 4.5 %, Stellenbosch 3.5 %.
- Vectoriser: the round-trip shift must stay below 0.05 px. Traces that share a junction must share their refined end
  point, otherwise the road graph disconnects.
- Submission: CSV `ID,geometry,metres_per_pixel` (last column blank), WKT `MULTILINESTRING`, and
  `MULTILINESTRING EMPTY` for empty tiles.

### Gotchas

- scikit-learn 1.9.1 gives different folds from the 1.6.1 pinned here. Do not recompute the folds to compare with past
  results: read `data/splits/folds.csv`. Python 3.14 has no prebuilt wheel of 1.6.1.
- `submission_from_probs.py` and `predict.py` start worker processes. In tests, keep them off (`workers=0`).
- Each probability file takes about 500 MB on disk, and `make submission` writes one more per submission.
- `kaggle/make_notebook.py` pins kernel versions and best epochs to the original runs.

## Scientific rules

- **Criterion first.** Write the hypothesis and the adoption criterion of every experiment in `docs/EXPERIMENTS.md`
  BEFORE running it, then the result and the decision, also when it fails.
- **Grouped validation.** Cross-validation groups are the train mosaics, so neighbouring tiles never sit on both sides
  of a split. The fold assignment depends on the scikit-learn version. The partition used in every result has
  1470/1370/1355/1589/1462 tiles and is stored in `data/splits/folds.csv`; the fold kernels on Kaggle assert those
  sizes.
- **No test leakage.** Never geolocate test tiles, never use OSM or the source dataset for test labels or locations, no
  pseudo-labels on test, no neighbouring test tiles as inference context.
- **Weights and external data** only with a verified licence, openly available without licence acceptance, and
  declared on the forum BEFORE their first use (README, "External data and weights"). Never ConvNeXt-V2 weights (non-commercial).
- **Metric.** Official score: 0.5 · buffered centreline F1 (micro over lengths, 1 m) + 0.3 · APLS + 0.2 · TOPO. F1 is
  implemented as specified; APLS and TOPO are APPROXIMATIONS, because the official parameters are unpublished. Use the
  **V1** convention (`scripts/diagnose_empty.py`): a tile with empty truth and empty prediction scores 1 in APLS and
  TOPO. It tracks the public leaderboard; V0 (skipping such tiles) does not.
- Choose thresholds with the challenge metric, never with mask F1.
- Fix all seeds.

## Data and security

- Never commit `data/`, `outputs/`, model weights or credentials. The only exception in `data/` is `data/splits/`
  (tile IDs, no imagery and no labels).
- Competition data goes in `data/zindi/` (`Train.csv`, `Test.csv`, `SampleSubmission.csv`), images as
  `images/<ID>.png`. It is not redistributed.
- Kaggle credentials live in `~/.kaggle/`. Never print them.

## Commits

- [Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`, `docs:`, `test:`, `ci:`, `chore:`,
  `build:`, `style:`. One logical change per commit, with formatting-only changes in their own `style:` commit.
- Commits written with an assistant end with its `Co-Authored-By:` trailer.
- Run `make test` and `make lint` before committing. Commit or push only when asked.

## Responsibility

Pablo is the author and must be able to explain every line. At the end of each task, summarise what changed and why,
in plain language: what it does, why it was needed, and what was not checked.
