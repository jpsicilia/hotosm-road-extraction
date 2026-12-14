# HOTOSM road centreline extraction — notes for coding assistants

Technical context for working on this repository. The project history and every experiment are in
`docs/EXPERIMENTS.md`; the overview is in `README.md`.

## Conventions
- Code, comments, docs and commits in English.
- Label claims as fact / estimate / inference / hypothesis; never present unverified numbers as fact.
- Every experiment gets its hypothesis and adoption criterion written down BEFORE it runs.

## Rules of the competition setting (kept for reproducibility)
- No test-label leakage: never geolocate test tiles, never use OSM or the source dataset for test labels or
  locations, no pseudo-labels on test, no neighbouring test tiles as inference context.
- Only openly available pretrained weights that need no licence acceptance. Never ConvNeXt-V2 tags (non-commercial).
- Fix all seeds.

## Environment
- Development machine has no CUDA: train on Kaggle only (one T4 per session, at most 2 GPU sessions at once).
  Local work is code, tests and CPU analysis. Python venv in `.venv/`.
- Data in `data/zindi/` (Train.csv, Test.csv, SampleSubmission.csv), images as `images/<ID>.png`. `data/` and
  `outputs/` are never committed.
- Kaggle credentials live in `~/.kaggle/` and are never printed or committed.

## Data and geometry facts
- Tiles 256 × 256 px; labels are OSM polylines clipped to the tile, pixel coordinates with (0, 0) at the top-left
  corner, so a pixel centre is at i + 0.5. 1 m ≈ 3.4 px (4.0 px in Stellenbosch).
- `metres_per_pixel` identifies the city (Freetown 0.2953/0.2954, Nairobi 0.2985, Stellenbosch 0.2477/0.2478).
  Test mix used for weighting: Freetown 92.0 %, Nairobi 4.5 %, Stellenbosch 3.5 %.
- Submission: CSV `ID,geometry,metres_per_pixel` (last column blank), WKT `MULTILINESTRING`, `MULTILINESTRING EMPTY`
  for empty tiles.

## Metric
- Official: 0.5 · buffered centreline F1 (micro over lengths, 1 m) + 0.3 · APLS + 0.2 · TOPO.
- `src/roadseg/metric.py`: F1 as specified; APLS and TOPO are APPROXIMATIONS (official parameters unpublished).
- Use the **V1** convention (`scripts/diagnose_empty.py`): a tile with empty truth and empty prediction scores 1 in
  APLS and TOPO. It matches the public leaderboard; V0 (skip such tiles) does not.
- Choose thresholds with the challenge metric, never with mask F1.

## Code map
- `src/roadseg/`: config, geometry (symmetric band masks, centre-line maps), cv (grouped folds), dataset, model,
  train, predict, tta, vectorize, metric, submission, spacenet, bench.
- Vectoriser: Zhang–Suen skeleton + sub-pixel centring along the normal (round-trip shift must stay < 0.05 px);
  traces sharing a junction share their refined end point (otherwise the graph disconnects).
- `scripts/` (main pipeline): EDA (`eda_csv.py`), train mosaics (`adjacency.py`), offline tuning and diagnosis
  (`tune_offline.py`, `diagnose_empty.py`), ensembles (`ensemble_probs.py`, `oof_probs.py`, `weight_search.py`),
  submissions (`submission_from_probs.py`).
- `scripts/experiments/`: one-off experiment scripts (`e01_round_trip.py`, `e13_empty_classifier.py`,
  `joint_tune.py`, `city_tune.py`, `edge_mosaic.py`, `mosaic_vectorize.py`, `overlay_labels.py`). They compute
  `ROOT` three levels up and import `diagnose_empty` from `scripts/`.
- `kaggle/make_notebook.py --mode <mode>` generates a notebook per run into `kaggle/notebook*/` (not versioned); `kaggle/upload_src.sh` uploads the code
  as a private dataset tagged with the git commit. Fold assignment depends on the scikit-learn version; the
  fold kernels assert the partition 1470/1370/1355/1589/1462.
- Tests: `.venv/bin/python -m pytest tests`.

## Working rules
- Wait for local background jobs by PID (`wait $pid` or `while kill -0 $pid`), never with a `pgrep -f` pattern
  that also matches the waiting command.
- Validation during training starts at epoch 4 by default (`--first-eval-epoch`): the first validation is slow.
