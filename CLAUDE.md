# HOTOSM African Highway Segmentation (Zindi) — project context

Talk to Pablo in **Spanish**. Code, comments, README and commits in **English** (D4).
Pablo wants direct, peer-level honesty, analogies over jargon, and no unverified claims
presented as fact: label everything as fact / estimate / inference / hypothesis.

## Challenge
- Zindi: https://zindi.world/competitions/hotosm-african-highway-segmentation
- Closes **13 Dec 2026**: submissions until 20:29 and final selection until 20:59, Brazil time (UTC-3, inference;
  confirmed on Zindi by Pablo, 10 Dec). **Our own hard limit for uploading: Sunday 13 Dec 17:00 Brazil time.**
  Private LB revealed 14 Dec. The laptop clock is UTC-3 too (Kaggle 12:10 UTC = local 09:10).
- 3 submissions/day, 80 total. Public ~28 % / private ~72 % of test. Pick 2 finals.
- Metric: 0.5 · buffered centreline F1 (micro, 1 m) + 0.3 · APLS + 0.2 · TOPO.
  APLS/TOPO parameters are NOT published (forum questions unanswered as of 3 Dec).
- Submission: CSV `ID,geometry,metres_per_pixel` (last column blank), one row per test tile,
  WKT `MULTILINESTRING` in pixel coords of the 256×256 tile, `MULTILINESTRING EMPTY` if none.

## Hard rules (do not break)
- **No test-label leakage.** Never geolocate test tiles, never use OSM / Hugging Face
  (`hotosm/fAIr-guru-td-highways`) / any online source to get test labels or locations,
  not even for training (official forum post, 2 Dec 2026).
- Do not use neighbouring test images as inference context (unanswered on the forum: avoid).
- Code and notebooks stay **private** until close (D1). Public after 14 Dec.
- Only open-licence external data and openly available pretrained weights; **disclose them on
  the forum** before relying on them. Fix all seeds: top 10 must reproduce the score.

## Environment
- Laptop: Ubuntu, 16 GB RAM, AMD integrated GPU → **no CUDA. Train only on Kaggle.**
  Local is for code, tests and CPU checks. Python venv at `.venv/`.
- Local data: `data/zindi/` (Train.csv, Test.csv, SampleSubmission.csv, VariableDefinitions.csv,
  ATTRIBUTION.txt). Images are inside `~/Descargas/HOTOSM_Train(2).zip` and `HOTOSM_Test(2).zip`
  (`zindi/images/<ID>.png`).
- Kaggle private datasets: `pablosicilia/road-extrension-data-train` (note the typo) and
  `pablosicilia/road-extension-data-test`. On Kaggle they mount under
  `/kaggle/input/datasets/pablosicilia/<slug>/zindi`; train and test are in different folders,
  so build a merged `DATA_DIR` with symlinks in `/kaggle/working/zindi` (11,794 images).
- Notion project page (Spanish, the research log): page id `41c45ec2-2acf-81ce-8f60-f19249d60480`.
  Databases there: Decisiones, Experimentos y submissions, Registro de afirmaciones, Bitácora.

## Data facts (verified by our own analysis on 24 Nov)
- Train 7,246 tiles, test 4,548; IDs disjoint and shuffled (no spatial info in IDs).
- `metres_per_pixel` = Web Mercator zoom-19 resolution (0.2985821·cos lat), 4 decimals →
  identifies the city (strong inference): 0.2953/0.2954 Freetown, 0.2985 Nairobi,
  0.2477/0.2478 Stellenbosch. Train 96.5 / 2.0 / 1.5 %, test 92.0 / 4.5 / 3.5 %.
- 23.7 % of train tiles are empty (Freetown 23–30 %, Nairobi 5 %, Stellenbosch 2 %).
- Labels: OSM polylines clipped to the tile frame, 2 decimals. Coordinate convention: (0,0) is the
  top-left **corner**; pixel i spans [i, i+1), so a pixel centre is i + 0.5.
  Median 8 vertices per tile, max 108. 1 m ≈ 3.4 px (4.0 px in Stellenbosch).
- Labels are incomplete and inconsistent (many alleys/footpaths unlabelled, others labelled);
  forum reports some lines 1–3 m off the road and dual carriageways drawn as two lines.

## Decisions (all taken 24 Nov; details in Notion)
- **D2 validation:** StratifiedGroupKFold, 5 folds, groups = mosaics of neighbouring train tiles
  (`data/derived/train_mosaic.csv`, column `cluster`; empty = singleton group), stratified by mpp
  band. Day to day use fold 0 only; all 5 folds to pick finals and threshold. Report per city and a
  total weighted to the test mix (92.0 / 4.5 / 3.5).
- **D3:** no external data in v1 (revisit 10 Dec; then SpaceNet 3 Khartoum first).
- **D5:** train and predict at full 256 px (the starter's 128 px round trip shifts lines ~0.5 px);
  the vectoriser must pass the E01 round-trip test with |shift| < 0.05 px.
- **D6:** city sampling weights Freetown 0.95, Nairobi 2.3, Stellenbosch 2.4; colour/brightness
  augmentation, 90° rotations and flips (applied to masks too). Revert if per-city CV disagrees.
- **D7** (changed 3 Dec): ImageNet-pretrained CNN encoder that needs no licence acceptance
  (torchvision ResNet-34, the default) **or DINOv2** (Apache 2.0; `--encoder dinov2_vits14`, weights via
  timm `vit_small_patch14_dinov2.lvd142m`). Condition (declare on the forum first) met:
  Pablo declared DINOv2 on the forum on 4 Dec. DINOv2 runs use their own Kaggle kernel
  `hotosm-roadseg-dinov2` (`make_notebook.py --mode dinov2`), never `hotosm-roadseg-train`.
  **ConvNeXt-Small approved (6 Dec)**: only `convnext_small.fb_in22k_ft_in1k` (ConvNeXt V1; Meta's
  facebookresearch/ConvNeXt repo is MIT with no exception for weights; timm card apache-2.0, no
  gating); `--encoder convnext_small`. **Declared on the Zindi forum on 6 Dec** (Pablo's reply in his
  thread "Pretrained model disclosure"), so runs with its pretrained weights are allowed.
  **Never** ConvNeXt-V2 tags (weights CC-BY-NC).
  **D7 updated by Pablo, 10 Dec: DINOv3 ViT-L/16 SAT-493M via timm (`vit_large_patch16_dinov3.sat493m`) approved**
  (replaces "only if organisers approve in writing"): Zindi only requires the model to be "openly available to
  everyone" and the DINOv3 License allows use (and redistribution with a copy of the licence). Conditions:
  (a) weights download with no token, gating or manual acceptance: **verified 10 Dec** in the CPU kernel
  `hotosm-roadseg-dinov3-check` (all HF credentials removed, `token=False`): repo `timm/vit_large_patch16_dinov3.sat493m`
  gated=False, revision ce148bd5ed3de1eb75ebdccafcb2c280bb3e8f7c, model.safetensors 1,212,347,640 bytes, SHA-256
  8d18337f766102f951ac0ca543a22536f58caeb6b6c33cfef73326f866791286; LICENSE.md (DINOv3 License, last updated
  19 Aug 2025, SHA-256 25d122eb...999e) saved in `outputs/dinov3_license/`. Note: Meta's own repo
  `facebook/dinov3-vitl16-pretrain-sat493m` is gated ("manual"); the timm copy is not. (b) Pablo declared it on the
  Zindi forum on 10 Dec. Any other `dinov3` tag still needs Pablo. **Pseudo-labels on test remain forbidden.**
- Choose the threshold with the challenge metric (buffered F1 at 1 m), never with mask F1.

## Experiments so far
- **E00** starter unchanged: public **0.18739** (24 Nov). Val loss still falling at epoch 5,
  best threshold at the grid edge (0.15), roads predicted in only 59.6 % of test tiles.
- **E01** round trip (perfect masks through the starter vectoriser): F1 ≈ 0.997–0.998, but a
  systematic shift of −0.61 to −0.79 px in x and y (≈0.5 px from the 128 px step).
- **E02** (planned): random 10 % vs mosaic fold, how much random CV inflates F1.
- **E03** (planned): per-city label/image offset using the E01 shift estimator on model predictions.
- **E04** (4 Dec) U-Net ResNet-34, 30 epochs, fold 0: best epoch 22, val F1 mix 0.4806 (thr 0.20, old grid
  edge); public with thr 0.20 submitted by Pablo. Plateau from epoch ~19; rule (F1(30)−F1(25) = +0.0044
  < 0.005) → keep 30 epochs for ResNet-34. Probabilities in `outputs/probs_e04/`.
- **E05** (4 Dec) offline tuning on E04: post-processing (gap closing, spur pruning) adds ≤ 0.001: off.
  Combined~ peaks at thr 0.05 (**0.4828**, plateau 0.05–0.08). Public with thr 0.05: **0.50451** (+0.010
  over thr 0.20): the approximate TOPO points the right way (sign, not size). Threshold grid now
  starts at 0.01.
- **E06** DINOv2 ViT-S/14 448 px and **E07** ConvNeXt-Small 256 px (`fb_in22k_ft_in1k`), 30 epochs, fold 0,
  own kernels (`hotosm-roadseg-dinov2`, `hotosm-roadseg-convnext`); validation every 2 epochs + last,
  F1 only during training (checkpoint by F1), guard at epoch 2 (stop if projected > 4 h / 2.5 h);
  save val and test probabilities. First E06 attempt (4 Dec) stopped by the old epoch-1 guard
  (epoch 1 = 1366 s, projected 11.4 h); timing benchmark (6 Dec, `outputs/timing/`): steady epoch
  359 s (DINOv2 448), 271 s (ConvNeXt), validation CPU search 148 s with APLS/TOPO.
- **E07 result** (6 Dec, 30 epochs, guard not triggered; train 112 s/epoch vs 112 s benchmarked, validation
  median 131 s vs ~159 s, epoch-2 validation 242 s): best epoch 26, val F1 mix 0.4759. Offline combined~
  **0.4823** at thr 0.02 (E04 0.4828): **not adopted**. **Ensemble E04 + E07** (mean of probabilities,
  `scripts/ensemble_probs.py`): combined~ **0.5002** at thr 0.25 (+0.0174; plateau ≥ 0.497 from 0.04 to 0.35),
  F1 mix 0.4946: **meets the criterion**. Outputs in `outputs/e07/`, `outputs/ens_e04_e07/`.
- **Adoption criterion for E06/E07, fixed 6 Dec BEFORE seeing results:** offline comparison on fold 0
  with `tune_offline.py` (grid from 0.01, no post-processing); metric = combined~ at the best threshold,
  against E04's **0.4828**. An encoder is adopted only if it improves by **≥ +0.010** (i.e. ≥ 0.4928).
  Also test offline the ensemble averaging E04 + E06 + E07 probabilities (same criterion).
- GPU quota: the Kaggle API (`get_accelerator_quota_statistics`) reports `totalTimeAllowed` 21,600 s
  (6 h, refresh 12 Dec 00:00 UTC); Settings → "Your Kaggle Quota" shows **30 h/week**. Used time agrees
  between both, so the **real cap is 30 h** (the API's 21,600 s stays unexplained). After every run,
  record the API value and the time used. Log:
  - 6 Dec 13:01–13:02, before E07: API 438 s used of 21,600 s; Settings 29 h 52 m available of 30 h (≈ 8 min used).
  - 7 Dec 08:29–08:31, after E07 / before E06: API 6,150 s used of 21,600 s (E07 ≈ 5,712 s = 1 h 35 min);
    Settings 28 h 17 min available of 30 h (Pablo, 08:31). Real limit: **30 h/week**.
- Kaggle allows at most **2 batch GPU sessions at once** (push refused 7 Dec: "Maximum batch GPU session
  count of 2 reached"); a QUEUED session counts. Our kernels ask only `enable_gpu: true` (no `machine_shape`);
  every run so far got one Tesla T4 (logs). E06 v3 queued from 08:29 while a new kernel started at once.
- **Folds depend on the scikit-learn version** (StratifiedGroupKFold computed at run time): the Kaggle image
  used by E04/E07 gives validation sizes 1470/1370/1355/1589/1462 for folds 0-4; local sklearn 1.9.1 gives
  ~1449 each. Offline scoring reads IDs from the .npz, so it is unaffected; the folds kernels assert the
  Kaggle partition before training.
- **E08** = E04 + E07 ensemble (mean of test probabilities, `outputs/e08/test_probs.npz`): submissions
  `outputs/e08_t025/` (thr 0.25, best combined~ offline) and `outputs/e08_t005/` (thr 0.05), 7 Dec, not uploaded.
- **E06 adopted** (7 Dec): v5 (code 4e03423, 30 epochs, best epoch 22, val F1 mix 0.4896), offline combined~
  **0.5025** at thr 0.03 (≥ 0.4928). Fold 0 ensembles: E04+E06 0.5035, E06+E07 **0.5101**, E04+E06+E07 0.5090
  (E04+E07 0.5002): E06 adds to the ensemble.
- **Out-of-fold, 5 folds, 7,246 tiles (7 Dec, `outputs/oof/`, `scripts/oof_probs.py`)**: combined~ at thr 0.05 /
  best: ResNet-34 0.4775 / 0.4775 (0.05), ConvNeXt 0.4723 / 0.4771 (0.02), **ResNet + ConvNeXt 0.4934 / 0.4937**
  (0.15; flat 0.04-0.25). Per-fold F1 mix at 0.05: ResNet 0.471 ± 0.013, ConvNeXt 0.470 ± 0.010, ensemble
  0.485 ± 0.012, ensemble better than both encoders in all 5 folds.
- **DINOv2 folds 1-4** (8 Dec, `hotosm-roadseg-folds-dinov2`, code 4e03423, 7.60 h of 9 h): best F1 mix 0.465 /
  0.475 / 0.475 / 0.495. **OOF at thr 0.05** (combined~): DINOv2 0.4896, R+D 0.4970, **C+D 0.5030**, R+C+D equal
  0.5015 (best 0.5033 at 0.20). Per-fold F1 mix: DINOv2 0.480 ± 0.012, C+D 0.492 ± 0.012, R+C+D 0.491 ± 0.012.
- **Ensemble weights** (`scripts/weight_search.py`, steps of 0.1, OOF, thr 0.05): best R/C/D 0.1/0.4/0.5 = 0.5043,
  +0.0028 over equal weights: below the +0.003 rule (Pablo, 8 Dec), so **equal weights** stay.
  Submission (c) `outputs/sub_c_rcd5f_t005/` (R 5f + C 5f + D 5f, equal, thr 0.05), 8 Dec, not uploaded.
- Submission (e) `outputs/sub_e_cd5f_t005/` (ConvNeXt 5f + DINOv2 5f, equal, thr 0.05), 8 Dec, not uploaded.
  Pablo uploads (c) and (e) on 8 Dec so the public LB breaks the tie.
- **TTA** (approved 8 Dec): `roadseg.tta`, kernels `hotosm-roadseg-tta-dinov2` and `hotosm-roadseg-tta-rc`
  (`make_notebook.py --mode tta_dinov2|tta_rc`), sources pinned to the evaluated versions (train 2, probs 1,
  dinov2 5, convnext 1, folds-resnet34 2, folds-convnext 1, folds-dinov2 1); each checkpoint checked for
  encoder/fold/epoch and against its saved val probabilities. **Rule: adopted if OOF combined~ of the equal-weight
  trio at thr 0.05 reaches >= 0.5045** (no-TTA 0.5015); also report C+D and each encoder. Do not rerun any
  training kernel while TTA runs.
- **E10** (criterion fixed 8 Dec BEFORE running): external data SpaceNet 3 Roads (CC BY-SA 4.0, allowed explicitly on
  the competition Data tab). Tiles 256x256 at our scale, lines -> 5 px bands with our code, tiles without valid
  image dropped (prepared in a CPU kernel). DINOv2 fold 0 with E06 v5 settings, ~30 % SpaceNet tiles in every
  batch, same total iterations as E06; validation on our fold-0 tiles only. **Adopted if fold-0 combined~
  >= 0.5125** (E06 + 0.010) **or if replacing E06 by E10 in the fold-0 trio raises it by >= 0.003.** No GPU until
  Pablo approves; never compete with TTA for slots. SROADEX rejected (0.5 m, Spain).
  Source (8 Dec): public bucket `s3://spacenet-dataset/spacenet/SN3_roads/train/AOI_*/` (anonymous HTTPS works);
  PS-RGB = 1300x1300 GeoTIFF uint16 (11-bit DN, uncompressed, EPSG:4326, 2.7e-6 deg/px), labels LineString
  GeoJSON (CRS84) and `*_road_labels.csv` with pixel WKT. Third-party Kaggle copies exist (not used: fidelity unknown).
  **Approved 8 Dec: Khartoum + Shanghai + Las Vegas (no Paris). Pablo declared SpaceNet 3 (source and licence) on
  the Zindi forum on 8 Dec, in his thread "Pretrained model disclosure".** Prep: `roadseg.spacenet` in the CPU
  kernel `hotosm-roadseg-spacenet` (`--mode spacenet_prep`; S3 keys, sizes and ETags in `provenance.csv`); 3 control
  overlays (one per city) shown to Pablo before training. Training: `--mode e10`, kernel `hotosm-roadseg-e10`,
  `--extra-per-batch 5` (5 of 16 = 31 %), 361 batches per epoch as E06.
- **TTA result** (8 Dec; tta-rc 0.60 h, tta-dinov2-b 0.81 h; v1 tta-dinov2 cancelled in the queue): all 15
  checkpoints passed (encoder/fold/epoch, saved val probs reproduced with diff 0.0). OOF combined~ at thr 0.05,
  no TTA -> TTA: ResNet 0.4775 -> 0.4890, ConvNeXt 0.4723 -> 0.4945, DINOv2 0.4896 -> 0.5026, C+D 0.5030 -> 0.5039,
  **R+C+D 0.5015 -> 0.5046: meets the rule (>= 0.5045) by 0.0001, TTA adopted.** With TTA the optimum moves up:
  trio 0.5153 at thr 0.15 (0.5124 at 0.10), C+D 0.5133 at 0.15. Outputs `outputs/tta/`, `outputs/oof/*_tta*`.
- **TTA submissions** (8 Dec, not uploaded): trio R+C+D 5f with TTA, equal weights (`outputs/test5f/rcd_5f_tta.npz`):
  `outputs/sub_f_rcd5f_tta_t010/` (thr 0.10) and `outputs/sub_g_rcd5f_tta_t015/` (thr 0.15). Threshold rule for
  TTA submissions: resolved 10 Dec, **0.15** (public g 0.5542, f 0.5540; see the submission rule below).
- E10 overlays accepted by Pablo and E10 launched (8 Dec 12:50, kernel `hotosm-roadseg-e10` v1, code d724795).
- SpaceNet tiles (8 Dec, kernel `hotosm-roadseg-spacenet` v1, 20.5 min CPU): 65,489 tiles (Khartoum 5,898, Shanghai
  31,838, Vegas 27,753; empty 15 / 29 / 15 %), 2,473 source files (23.35 GiB) in provenance.csv. Control overlays in
  `outputs/spacenet/overlays_typical/` (typical tiles) and `outputs/spacenet/spacenet/overlays/` (longest roads).
- GPU quota 8 Dec 07:43 (API): 73,313 s used (20.4 h of 30 h).
- **E10 result** (8 Dec, v1 code d724795, 30 epochs, ~1.93 h GPU, train 190 s/epoch, val ~50 s): best epoch 24, val F1
  mix 0.4919. Offline combined~ **0.5015** at thr 0.04 (E06 0.5025; < 0.5125). Fold-0 trio E04+E07+E10 **0.5105** at
  thr 0.25 vs E04+E07+E06 0.5090 (+0.0015; at thr 0.05: 0.5064 vs 0.5067): **not adopted** (both branches of the rule
  fail). Per city at best: F1 Freetown 0.485 (E06 0.483), Nairobi 0.536 (0.562), Stellenbosch 0.580 (0.548).
  Outputs `outputs/e10/`, `outputs/ens_e04_e07_e10/`. GPU quota after E10 (API, 14:58): 85,437 s used (23.7 h of 30 h).
- **E11** (criterion fixed 9 Dec BEFORE running): ResNet-34 with the tile enlarged x2 (256 -> 512, bilinear) before the
  network, logits back to 256 (bilinear = 2x2 mean) before loss and vectoriser (`--input-scale 2`, `UpscaledInput`).
  Fold 0, E04 settings with the new validation (as E09 without the orientation head), val and test probs saved.
  **Adopted if fold-0 combined~ at thr 0.05 >= 0.4928** (E04 + 0.010) **or if replacing E04 by E11 in the fold-0 trio
  raises it by >= 0.003.** Pablo: launch directly only if the cost is <= 2 h. Estimate 9 Dec: ~2.0 h (range 1.6-2.8 h;
  CPU step ratio 512/256 = 3.9x on E04/E09 timings), so guard `MAX_HOURS 2.0` at epoch 4. Kernel `hotosm-roadseg-e11`
  (`make_notebook.py --mode e11`).
  **v1 (9 Dec, code 56ed51c) STOPPED by the guard at epoch 4**: projected 2.14 h > 2.0 h. Train 179 s/epoch, validation
  58 s, but the FIRST validation (epoch 2) took 1,433 s (0.40 h; E09 923 s, E10 219 s; later ones ~50-60 s). Val F1 mix
  epoch 2 0.4173, epoch 4 0.4142. Not relaunched (needs Pablo). GPU quota API after the stop: timeUsed 1,359.7 s
  (was 85,437 s on 8 Dec; refresh still 12 Dec 00:00 UTC): unexplained, check Settings.
  **v2 approved 9 Dec (option B)**: first validation at epoch 4, guard 2.0 h, estimate ~1.8 h.
  **E11 v2 result** (9 Dec 11:18-13:27, code 704160a, 30 epochs, GPU 6,610 s = 1.84 h by API delta; epoch-4 projection
  1.81 h; train 187 s/epoch, val ~52 s): best epoch 22, val F1 mix 0.4869 (thr 0.20). Offline combined~ at thr 0.05
  **0.4878** (E04 0.4828, +0.0050; < 0.4928); best 0.4913 at thr 0.20. Fold-0 trio E11+E06+E07 at thr 0.05 **0.5066** vs
  E04+E06+E07 0.5067 (-0.0001); at best thr 0.25: 0.5105 vs 0.5090 (+0.0015): **not adopted** (both branches fail).
  F1 at 0.05 Freetown/Nairobi/Stellenbosch 0.478/0.526/0.585 (E04 0.475/0.504/0.565). Outputs `outputs/e11/`,
  `outputs/ens_e06_e07_e11/`. GPU quota API 9 Dec ~14:35: timeUsed 7,969 s (counter still reset vs 8 Dec, unexplained).
- **Offline analysis 9 Dec (no GPU; rule: change only if +0.003):**
  - Fold 0, no TTA, 5 members E04+E06+E07+E10+E11 equal weights (`outputs/ens5_fold0/`) vs trio E04+E06+E07: at thr 0.05
    **0.5046 vs 0.5067 (-0.0021)**; best 0.5162 at thr 0.20 vs trio best 0.5090 at 0.25 (+0.0072, but a spike: 0.5112 at
    0.15, 0.5135 at 0.25). For test it would need E10/E11 on folds 1-4 (~15 h GPU) or fold-0-only members.
  - OOF TTA trio, post-processing grid (thr 0.10-0.20 x gaps 0/2/4/6 m x spurs 0/2/4 m, `outputs/oof/postproc_rcd_5f_tta.csv`):
    best 0.5156 (thr 0.175, gaps 6, spurs 0) vs 0.5153: **+0.0003, post-processing stays off.**
  - OOF TTA trio, weights (0.1 grid + exact equal, thr 0.10/0.125/0.15/0.175/0.20, `outputs/oof/weights_tta_t010_t020.csv`):
    best R/C/D 0.3/0.3/0.4 at 0.15 = 0.5164 vs 0.5153: **+0.0011, equal weights stay.** Equal weights by threshold:
    0.5124 / 0.5143 / 0.5153 / 0.5156 / 0.5152.
  - DINOv3 ViT-L/16 256 px fold 0 cost (estimate from the 8 Dec benchmark, NOT prepared): 30 epochs x 360 s train
    (3.00 h) + 14 validations x 69 s (0.27 h) + final prediction 0.04 h + 8-way test TTA 4,548 x 0.021 s x 8 (0.21 h)
    + setup ~0.17 h = **~3.7 h** (3.8 h with val TTA; range ~3.4-4.1 h). Only if organisers approve the licence.
- **Decisive test, fold 0 with TTA (criterion fixed 9 Dec BEFORE running):** kernel `hotosm-roadseg-tta-e10-e11` v1
  (`--mode tta_e10_e11`, sources pinned E10 v1 / E11 v2, code 704160a; estimate 0.36 h, used 1,044 s = 0.29 h): both
  checkpoints passed (encoder/fold/epoch, saved val probs reproduced with diff 0.0). Trio = fold-0 TTA parts of R/C/D;
  five = trio + E10 + E11 TTA, equal weights (`outputs/fold0_tta/`). Combined~ trio -> five: 0.10 0.5169 -> 0.5185,
  0.125 0.5186 -> 0.5206, **0.15 0.5206 -> 0.5225 (+0.0019)**, 0.175 0.5210 -> 0.5230 (+0.0020), 0.20 0.5201 -> 0.5233
  (+0.0032), 0.225 0.5205 -> 0.5220, 0.25 0.5196 -> 0.5226. Plateau 0.15-0.20 mean +0.0024 (min +0.0019).
  Rule (>= +0.003 at 0.15 or on the plateau 0.15-0.20): **not met** at 0.15 nor as plateau level (only the single point
  0.20 reaches +0.0032). Folds 1-4 kernels for E10/E11 NOT prepared (conditional on passing). GPU quota API after:
  timeUsed 9,014 s.
- **Submission h** (Pablo, 10 Dec; no GPU, not uploaded): R 5f + C 5f + D 5f (each the TTA mean of its 5 folds) + E10 fold 0
  TTA + E11 fold 0 TTA, the 5 with equal weights (`outputs/test5f/five_m_tta.npz`), thr 0.175 (centre of the plateau):
  `outputs/sub_h_5m_tta_t0175/submission.csv`, validated (4,548 rows, IDs/order as e04_t005), roads in 74.4 % of tiles,
  24.9 % of geometries identical to g. **Candidate for the second final selection, not a replacement for g.**
- **E12** (criterion fixed 10 Dec BEFORE running): DINOv3 ViT-L/16 SAT-493M (`--encoder dinov3_vitl16_sat`, our DINOv2
  decoder, blocks 5/11/17/23, ViT branch re-normalised to the SAT mean/std 0.430/0.411/0.296, 0.213/0.156/0.143) at 256 px
  (16 x 16 tokens), fold 0, 20 epochs, encoder lr x 0.1, validation from epoch 4 every 2, guard 2.8 h, val/test probs
  saved; kernel `hotosm-roadseg-e12` (`--mode e12`). **Rule: with TTA on fold 0, trio + E12 (equal weights) must beat
  the fold-0 TTA trio by >= 0.003 on the plateau 0.15-0.20** (trio fold-0 TTA: 0.5206 / 0.5210 / 0.5201 at
  0.15 / 0.175 / 0.20).
  **Measured in V1 (Pablo, 10 Dec).** Fold-0 TTA trio in V1 at 0.15 / 0.175 / 0.20: 0.5649 / 0.5663 / 0.5659 without
  the max < 0.4 rule, 0.5727 / 0.5726 / 0.5723 with it (`outputs/fold0_tta/v1_trio/`); compared with the rule on both
  sides (it is adopted), both reported. v1 of `hotosm-roadseg-e12` was cancelled by Pablo while queued (08:18-09:01, no
  GPU used); relaunched unchanged as kernel **`hotosm-roadseg-e12-b`** (`--mode e12_b`, code dataset as b6b313f), pushed
  10 Dec 09:10. Needs a fold-0 TTA kernel after training (~0.3 h). Estimate ~2.4 h (benchmark 8 Dec).
- **Local metric is V1 from 10 Dec (Pablo)**: a tile with empty truth AND empty prediction scores 1 in APLS and TOPO
  (`scripts/diagnose_empty.py`, convention V1; V0 = the old one, such tiles skipped). Reason: V1 matches the public LB
  (g 0.5589 vs public 0.5542, f 0.5539 vs 0.5540, ResNet thr 0.05 0.5240 vs 0.5045) while V0 did not (0.5153 / 0.5124 /
  0.4775). **Every +0.003 rule is measured in V1 from now on.** Earlier combined~ figures in this file are V0.
- **Diagnosis 10 Dec (OOF TTA trio, thr 0.15, `outputs/diag_empty/`)**: groups truth/pred EE 1,389, EN 330, NE 476, NN 5,051;
  V1 oracles EN +0.026, NE +0.048. Format checked: empty tiles written as `MULTILINESTRING EMPTY` (as Train.csv and
  the starter). **Adopted: tile empty if its max probability < 0.4** (V1 +0.0064 at 0.15; V0 +0.0027). Component length
  filters and min predicted length: < +0.003. **Mosaic vectorisation discarded** (OOF label mosaics: V1 +0.0010 to +0.0015;
  `scripts/mosaic_vectorize.py`); test mosaics from image edges (`scripts/edge_mosaic.py`; train check recall 0.897,
  precision 1.0): 53 mosaics, 98.3 % of test tiles with a neighbour; **not used** (neighbouring test images rule).
- **Submission i** (10 Dec, not uploaded): the 5 members of h + empty if max prob < 0.4, thr 0.15 (best V1 on fold 0 five,
  0.5742; 0.10-0.20: 0.5727/0.5734/0.5742/0.5739/0.5737), `outputs/sub_i_5m_tta_t015_pmax04/submission.csv`, validated,
  1,402 test tiles emptied by the rule, roads in 69.2 % of tiles.
  **Public (Pablo, 10 Dec): i = 0.56038, +0.0054 over h; V1 had predicted +0.0064 for the rule: V1 validated.**
- **E13** (criterion fixed 10 Dec BEFORE running, CPU): tile classifier empty / roads (logistic regression or depth-3 tree)
  on trio TTA OOF features (max, mean, p90, p99, vectorised length at 0.05/0.10/0.15/0.20, max per encoder), trained and
  evaluated out-of-fold on the 5 folds with model / cut-off / t_low chosen inside each outer fold; tiles classified "roads"
  but empty at the normal threshold retried at t_low 0.03-0.10. **Adopted if V1 beats the simple max < 0.4 rule by >= 0.003.**
  `scripts/e13_empty_classifier.py`, outputs `outputs/e13/`.
  **E13 result (10 Dec): not adopted.** Nested OOF V1 vs simple rule at 0.10/0.125/0.15/0.175/0.20: 0.5645/0.5652/0.5654/
  0.5652/0.5650 vs 0.5647/0.5654/0.5653/0.5651/0.5644 (max +0.0006). OOF AUC logreg 0.940, tree 0.938, max prob alone
  0.940: the extra features add nothing over the max. Retrying at a lower threshold was never chosen inside the folds.
- **Joint re-tuning in V1** (Pablo, 10 Dec, criterion fixed before; `scripts/joint_tune.py`, `outputs/joint_tune/`): OOF TTA trio,
  thr 0.125-0.20 x empty if max < 0.30-0.50 x drop parts < 0/5/10 m x empty if length < 0/5/10/20 m x gap closing 0/12/20 px
  with min bridge probability 0/0.05/0.10 (1,680 configs), chosen inside each fold, scored out of fold. **Not adopted**:
  nested V1 0.5652 vs base (max < 0.4, thr 0.15) 0.5652 (+0.00001); best config on the whole OOF 0.5655 (optimistic).
  Every fold chose thr 0.15, gap 20 px with min prob 0.10, max rule 0.40-0.45: the base is already at the optimum.
  No submission j.
- **Per-city threshold and line shift** (10 Dec, `scripts/city_tune.py`, `outputs/city_tune/`; OOF TTA trio, max < 0.4 rule,
  thr 0.125-0.20 x dx, dy in -0.5..+1 px, chosen per city inside each fold): **not adopted**, nested V1 0.5658 vs 0.5652
  (+0.0006). Freetown: optimum shift 0 (base 0.5665 vs best 0.5665). Stable shifts in the small cities (all folds):
  Nairobi dx +0.5, dy -0.5 (city V1 0.546 -> 0.555), Stellenbosch dy +1.0 (0.556 -> 0.572), but they weigh 8 % of test.
- **E12-b result** (10 Dec, queued 09:10, RUNNING 10:11-13:13, code b6b313f; weights downloaded with no token, licence copy
  SHA-256 25d122eb...999e as checked): 20 epochs, train 336 s/epoch (benchmark 360), validation ~60 s, epoch-4 projection
  2.06 h; **best epoch 14, val F1 mix 0.4916** (E06 0.4896), then down to 0.4844 at epoch 20 (overfits after 14).
  GPU quota API after: timeUsed 16,600 s (was 9,014 s: +2.11 h). Outputs `outputs/e12/`.
  Fold 0 **without TTA**, V1 (`outputs/e12/v1_notta/`), with the max < 0.4 rule, thr 0.05/0.10/0.15/0.20/0.25:
  E12 alone 0.5546/0.5502/0.5481/0.5470/0.5464 (E06 0.5499/0.5476/0.5454/0.5438/0.5439); trio E04+E06+E07
  0.5644/0.5644/0.5635/0.5640/0.5635 -> trio + E12 **0.5673/0.5690/0.5709/0.5726/0.5717** (+0.007 to +0.009 on 0.15-0.20).
  The rule is decided WITH TTA: kernel `hotosm-roadseg-tta-e12` (`--mode tta_e12`, source e12-b v1 pinned), pushed 13:37.
  TTA notebooks now define ENCODER (the dependencies cell needs it for DINOv3).
- **Submission k** (10 Dec, not uploaded; Pablo asked for something to upload today): R 5f TTA + C 5f TTA + D 5f TTA + E12 fold 0
  (no TTA), equal weights (`outputs/test_k/rcd5f_tta_e12f0.npz`), empty if max < 0.4, thr 0.15:
  `outputs/sub_k_rcd5f_tta_e12f0_t015_pmax04/submission.csv`, validated, 1,454 tiles emptied, roads in 68.0 %,
  29.8 % of geometries identical to i. Evidence: fold 0 without TTA only (trio + E12 +0.007 to +0.009 V1).
- **Plan to the close (Pablo, 10 Dec; public LB: rank 50 = 0.6101, 1st = 0.6731; we were 185th at 0.555 before i):**
  calendar below. Ideas taken from public sources (no code copied): Kaggle notebook
  sangampaudel77/zindi-competition and the forum (DINOv3 sat493m + full-resolution CNN branch; threshold on a mix of a
  wide-mask map and a centre-line map); repo mxm-1x reports soft-clDice did not help.
- **Calendar to the close (Pablo, 10 Dec; Brazil time, UTC-3):**
  - Thu 10: E12 (kernel `hotosm-roadseg-e12-b`) and the per-city threshold/shift tuning on CPU.
  - Fri 11 (CPU only): prepare E14, E15 and the E12 folds 1-4 kernels, tested locally, ready to launch.
  - Fri 11 21:00 (= 12 Dec 00:00 UTC, new GPU quota): launch E14 and E15; then the E12 folds 1-4 if E12 passes.
  - Sat 12: apply what wins to the best encoder; out-of-fold in V1; test submissions.
  - Sun 13: no new training; only final submissions and selection, uploaded by 17:00.
  - **Nothing unfinished by Saturday 12 Dec 23:00 goes into the final.**
- **E14** (criterion fixed 10 Dec BEFORE running): ResNet-34 fold 0 as E04 (new validation), two outputs: the 5 px band and
  a thin soft centre line (Gaussian of the distance to the label line, sigma ~1 px) as a second head; inference on a mix
  of the two maps. **Adopted if fold-0 V1 (no TTA, empty if max < 0.4, best pixel threshold in 0.03-0.30 for each model)
  beats E04 under the same protocol by >= 0.003.** ~1 h GPU.
- **E15** (criterion fixed 10 Dec BEFORE running): ResNet-34 fold 0 as E04 without city sampling weights (D6 off; Freetown
  is 92 % of test). **Adopted if fold-0 V1 beats E04 by >= 0.003** (same protocol as E14). ~1 h GPU.
- **E16** (criterion fixed 10 Dec BEFORE running; Pablo: "haz lo mejor"): E12 with the 1/2 and 1/4 skips from an ImageNet
  ResNet-34 (torchvision, BSD-3) instead of two shallow random conv blocks (`--encoder dinov3_vitl16_sat_r34`). Note: our
  DINOv2/DINOv3 model ALREADY had a shallow full-resolution CNN branch (stem at 1/1, 1/2, 1/4), so idea (a) of the public
  notebook was partly in E12. 14 epochs, guard 2.2 h, kernel `hotosm-roadseg-e16` (`--mode e16`). **Adopted if fold-0 V1
  (no TTA, max < 0.4 rule, best thr in 0.03-0.30) beats E12 under the same protocol by >= 0.003.**
- **Prepared 10 Dec (code ready, tested on CPU: 134 tests + smoke training of E14/E15 + TTA reload of an E14 checkpoint):**
  kernels `hotosm-roadseg-e14`, `-e15`, `-e16` and E12 folds `hotosm-roadseg-folds-dinov3-a` (folds 1-2) and `-b`
  (folds 3-4), 14 epochs each (Pablo approved 14 instead of 20, 10 Dec), budget 4 h per kernel. E14 also saves
  `val_probs_band.npz` / `val_probs_line.npz` to choose the mix offline. Code dataset must be re-uploaded before launching.
- **First validation at epoch 4 by default (Pablo, 9 Dec) for every future run**: `roadseg.train --first-eval-epoch`
  (default 4; 1 = old behaviour; the last epoch always validates). Reason: the epoch-2 validation took 923-1,433 s.
- **Submission rule: without TTA threshold 0.05** (Pablo, 7 Dec: low thresholds beat the local optimum twice on public);
  **with TTA threshold 0.15** (Pablo, 10 Dec: public confirmed it, g at 0.15 = 0.5542 vs f at 0.10 = 0.5540).
  Ensemble submissions, not uploaded: `outputs/sub_a_rc5f_t005/` (ResNet 5 folds + ConvNeXt 5 folds) and
  `outputs/sub_b_rc5f_e06_t005/` (+ E06), test = mean of each encoder's fold models, then equal-weight mean.
- **Training validation (7 Dec)**: thresholds 0.05/0.10/0.20/0.30/0.50, F1 only; guard at epoch 4 with the median
  training time and the last validation (`project_run`). Full grid from 0.01 only in `tune_offline.py`.
- **E09** (criterion fixed 7 Dec BEFORE running): multitask road orientation (Batra et al., CVPR 2019), 36 classes
  of 5 degrees over 0-180 (undirected) inside the 5 px band, second head on the same decoder, cross-entropy on road
  pixels only, weight 0.5; masks only at inference. ResNet-34 fold 0 as E04 with the new validation, kernel
  `hotosm-roadseg-orient` (`--mode orient`). Adopted if offline combined~ fold 0 ≥ 0.4928; also check APLS~.
- **E09 result** (8 Dec, v1 code fcdbe7e, 30 epochs, 0.99 h): val F1 mix 0.4897 (epoch 30, still rising) but
  offline combined~ **0.4766** at thr 0.15 (E04 0.4828): **not adopted**. F1 up (+0.008 at best F1) while
  APLS~ **down** (0.410 vs 0.432) and TOPO~ down (0.544 vs 0.563): the orientation head did not help connectivity.
- **DINOv3 timing only** (Pablo, 7 Dec): `vit_large_patch16_dinov3` architecture WITHOUT weights (`roadseg.bench`,
  kernel `hotosm-roadseg-timing-dinov3`); never download DINOv3 weights (D7 unchanged).
  Result (8 Dec, T4, `outputs/timing_dinov3/`, no weights downloaded): 256 px batch 16: 0.998 s/it, 10.3 GiB,
  epoch 429 s (train 360 + val 69), 44 epochs in 5 h (eval every 2); 448 px: OOM at batch 16, batch 8: 1.428 s/it,
  11.6 GiB, epoch 1154 s, 15 epochs in 5 h. (DINOv2-S 448: 359 s/epoch.)
- **Folds 1-4** (approved 7 Dec): kernels `hotosm-roadseg-folds-resnet34` (budget 5 h) and
  `hotosm-roadseg-folds-convnext` (8 h), `make_notebook.py --mode folds_resnet34|folds_convnext`; E07 settings;
  outputs `/kaggle/working/fold<k>/` (val_probs, test_probs, run/best.pt).
- Clean leaderboard reference: ~0.63 top, ~0.57 top 50, ~0.54 top half (24 Nov). Public LB now has
  1.0/0.99 scores that are almost certainly leaks: ignore them.

## Working rules for background jobs
- **Waiting for a local job: wait by PID** (save `$!`, then `wait $pid` or `while kill -0 $pid; do sleep 20; done`).
  Never `pgrep -f` with a pattern that also appears in the waiting command line: it matches itself and waits
  forever (happened twice, 7-8 Dec, delaying the OOF grid and the weight search).

## Existing code
- `scripts/`: `eda_csv.py`, `adjacency.py` (builds `train_mosaic.csv`), `e01_round_trip.py`
  (contains the starter's vectoriser, a pixel and a length buffered-F1, and the shift estimator),
  `overlay_labels.py`.
- `src/roadseg/` (3 Dec): config, geometry (symmetric band masks), metric (buffered F1, shift
  estimator, APPROXIMATE APLS/TOPO/combined), cv (D2), dataset, model, train, predict, vectorize,
  submission. Run tests with `.venv/bin/python -m pytest tests`.
- Vectoriser facts (3 Dec, measured): starter Zhang–Suen thinning is biased ~−0.2 px even at 256 px;
  sub-pixel centring along the normal fixes it (round trip +0.02 px). Traces sharing a junction must
  share the refined end point, or the graph disconnects (approx APLS 0.78 instead of 0.98).
- Vectoriser post-processing (4 Dec), off by default, distances in metres: `close_gaps_m` (bridge two
  loose ends that point at each other) and `prune_spurs_m` (drop short branches off a junction).
- `scripts/tune_offline.py` (4 Dec): threshold × gap × spur grid on saved fold-0 validation
  probabilities (`val_probs.npz`, float16), reports F1 / APLS~ / TOPO~ / combined~ per city and test mix.
- `kaggle/`: `upload_src.sh` (private code dataset; accepts `~/.kaggle/access_token`, CLI 2.2.5 in
  `.venv` needs `six`), `make_notebook.py --mode smoke|full|dinov2|convnext|orient|probs|timing|timing_dinov3|folds_resnet34|folds_convnext|folds_dinov2|tta_dinov2|tta_rc|tta_dinov2_b|spacenet_prep|e10|e11|e12|timing_dinov2_large|tta_e10_e11`.
- `src/roadseg/bench.py` (6 Dec): timing benchmark; `scripts/submission_from_probs.py`: CPU submission
  from saved test probabilities; `scripts/ensemble_probs.py` (7 Dec): mean of several models' saved probabilities.

## Next work (in order)
1. `src/` package: metric (buffered F1 per the challenge page; APLS/TOPO approximations clearly
   labelled as such), CV split, dataset (5 px band masks at 256), model (U-Net + ResNet-34
   ImageNet, e.g. segmentation-models-pytorch), training, vectoriser, predict, submission checks.
2. `tests/`: vectoriser round trip (|shift| < 0.05 px), submission format, CV has no group overlap.
3. Kaggle notebook built from `src/`; push and monitor with the Kaggle CLI (credential: `~/.kaggle/access_token`)
   (never print or commit the token).
4. Log every experiment in Notion (hypothesis and success criterion written BEFORE running).
