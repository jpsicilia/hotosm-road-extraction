# Experiment log

The research log of the project, cleaned up from the working notes kept during the competition
(24 Nov – 13 Dec 2026). Every experiment had its hypothesis and **adoption criterion written down before it was
run**; the result and the decision follow. Negative results are kept on purpose.

Conventions used below:

- **Fold 0** is the day-to-day validation fold; **OOF** (out-of-fold) means all 7,246 training tiles, each scored
  by the model of the fold that did not train on it.
- **combined~** is our local approximation of the official metric (0.5 · buffered F1 + 0.3 · APLS + 0.2 · TOPO).
  F1 follows the challenge page (micro over line lengths, 1 m buffer); **APLS and TOPO are approximations**,
  because the organisers never published their parameters. All scores are weighted to the test city mix
  (Freetown 92.0 %, Nairobi 4.5 %, Stellenbosch 3.5 %).
- **V0 / V1** are two conventions for tiles where the truth and the prediction are both empty (see "The V1
  finding"). Figures before 10 Dec are V0; from 10 Dec every rule is measured in V1.
- "Public" is the public leaderboard: the public leaderboard is a subset of the test set; the private leaderboard is the rest.

## 1. Data facts (own analysis, 24 Nov)

- Train 7,246 tiles, test 4,548, 256 × 256 px RGB. IDs are disjoint and shuffled (no spatial information).
- `metres_per_pixel` is the Web Mercator zoom-19 resolution (0.2985821 · cos lat), so it identifies the city
  (strong inference): Freetown (0.2953/0.2954), Nairobi (0.2985), Stellenbosch (0.2477/0.2478).
  Train 96.5 / 2.0 / 1.5 %, test 92.0 / 4.5 / 3.5 %.
- 23.7 % of train tiles have no road (Freetown 23–30 %, Nairobi 5 %, Stellenbosch 2 %).
- Labels are OSM polylines clipped to the tile, 2 decimals; (0, 0) is the top-left corner of the tile, so a pixel
  centre is at i + 0.5. Median 8 vertices per tile. 1 m ≈ 3.4 px (4.0 px in Stellenbosch).
- Labels are incomplete and inconsistent (many alleys and footpaths unlabelled, others labelled).
- Neighbouring train tiles can be stitched back into mosaics by matching the label lines that cross a shared
  border (`scripts/adjacency.py`): 3,452 tiles in 750 mosaics (largest 259 tiles).

## 2. Design decisions

| ID | Decision |
| --- | --- |
| D2 | Validation: `StratifiedGroupKFold`, 5 folds, groups = the train mosaics (so neighbouring tiles never sit on both sides of a split), stratified by city. Fold 0 day to day, all 5 folds to pick finals and thresholds. |
| D5 | Train and predict at the native 256 px (the starter's 128 px round trip shifts lines by ~0.5 px). |
| D6 | City sampling weights (Freetown 0.95, Nairobi 2.3, Stellenbosch 2.4); dihedral and colour augmentation. |
| D7 | Only openly available pretrained weights that need no licence acceptance: torchvision ResNet-34, ConvNeXt-Small V1, DINOv2 ViT-S/14, later DINOv3 ViT-L/16 SAT-493M (timm copy, verified to download without a token). Never ConvNeXt-V2 (non-commercial weights). All pretrained weights and external data were declared on the competition forum, in the thread 'Pretrained model disclosure (Pablo_Sicilia)': ResNet-34 and DINOv2-S on 4 Dec, ConvNeXt-S on 6 Dec, SpaceNet 3 on 8 Dec, **DINOv3 on 15 Dec: late, after its use in E12 (10 Dec) and after the close (13 Dec)**. The first post (4 Dec, 09:42) declared ResNet-34 (torchvision ImageNet weights) and DINOv2-S; each later entry is a reply in the same thread. |
| Rules | No test-label leakage: never geolocate test tiles, never use OSM or the source dataset for test, no pseudo-labels on test, no neighbouring test tiles as inference context. All seeds fixed. |

## 3. Experiments

| ID | Date | Hypothesis / change | Criterion (fixed before) | Result | Decision |
| --- | --- | --- | --- | --- | --- |
| E00 | 24 Nov | Official starter, unchanged | Baseline | Public **0.18739**; validation loss still falling at epoch 5, roads in only 59.6 % of test tiles | Baseline |
| E01 | 24 Nov | Perfect masks through the starter vectoriser: how much does vectorisation lose? | Measurement | F1 0.997–0.998, but a systematic shift of −0.61 to −0.79 px (128 px round trip + Zhang–Suen bias) | Own vectoriser with sub-pixel centring (round trip +0.02 px) |
| E04 | 4 Dec | U-Net ResNet-34 at 256 px, 30 epochs, fold 0 | Baseline for later rules | Best epoch 22, val F1 mix 0.4806; combined~ 0.4828 at thr 0.05 | Adopted (first model) |
| E05 | 4 Dec | Threshold and post-processing (gap closing, spur pruning) on E04 | Offline | Post-processing ≤ +0.001; best threshold 0.05 (combined~ 0.4828). Public at thr 0.05: **0.50451** (+0.010 over thr 0.20) | Low threshold kept, post-processing off |
| E06 | 4–7 Dec | DINOv2 ViT-S/14 at 448 px (light conv decoder + shallow full-res CNN skips) | combined~ ≥ 0.4928 (E04 + 0.010) | combined~ 0.5025 at thr 0.03 | **Adopted** |
| E07 | 6 Dec | ConvNeXt-Small (in22k → in1k) U-Net at 256 px | Same rule | combined~ 0.4823 alone, but E04 + E07 ensemble 0.5002 (+0.017) | Adopted as ensemble member |
| — | 7–8 Dec | Folds 1–4 for the three encoders; ensemble of the three (R + C + D) | — | OOF combined~ at thr 0.05: ResNet 0.4775, ConvNeXt 0.4723, DINOv2 0.4896, **trio 0.5015** | Trio with equal weights |
| — | 8 Dec | Ensemble weights (grid of 0.1) | ≥ +0.003 over equal weights | Best 0.1/0.4/0.5 = +0.0028 | Equal weights stay |
| TTA | 8 Dec | 8-way dihedral test-time augmentation for the 15 fold models | OOF trio ≥ 0.5045 at thr 0.05 | 0.5015 → **0.5046**; optimum moves to thr 0.15 (0.5153) | **Adopted**; public g (thr 0.15) **0.5542** vs f (thr 0.10) 0.5540 |
| E09 | 8 Dec | Multitask road orientation (Batra et al., CVPR 2019): second head with 36 direction classes | combined~ ≥ 0.4928 | F1 up (+0.008) but APLS~ down (0.410 vs 0.432), combined~ 0.4766 | Not adopted |
| E10 | 8 Dec | External data: SpaceNet 3 Roads (Khartoum, Shanghai, Las Vegas) as 31 % of every DINOv2 batch | Fold-0 combined~ ≥ 0.5125, or +0.003 replacing E06 in the trio | 0.5015 alone; trio +0.0015 | Not adopted |
| E11 | 9 Dec | ResNet-34 with the tile enlarged ×2 (512 px) before the network | ≥ 0.4928 at thr 0.05, or +0.003 in the trio | 0.4878 alone; trio −0.0001 at thr 0.05 | Not adopted |
| — | 9 Dec | E10 + E11 as extra ensemble members, with TTA, fold 0 | +0.003 on the plateau thr 0.15–0.20 | +0.0019 to +0.0032 (mean +0.0024) | Not adopted (submission h kept as a candidate) |
| Diagnosis | 10 Dec | Breakdown by tile type (truth empty / predicted empty), oracles, tile-level rules | Any rule ≥ +0.003 | Led to the **V1 finding**; rule "tile empty if max probability < 0.4": V1 +0.0064 | **Adopted** (submission i, public **0.56038**) |
| Mosaic | 10 Dec | Vectorise stitched train mosaics instead of single tiles (fewer cuts at borders) | ≥ +0.003 | V1 +0.0010 to +0.0015 | Not adopted (and it would have needed neighbouring test tiles) |
| E13 | 10 Dec | Classifier empty / non-empty tile (logistic regression or small tree) on probability features; retry missed tiles at a lower threshold | V1 ≥ simple rule + 0.003, nested OOF | −0.0002 to +0.0006; AUC 0.940, the same as the max probability alone | Not adopted |
| Joint tuning | 10 Dec | 1,680 post-processing configurations (threshold, empty rule, component and length filters, probability-gated gap closing), chosen inside each fold | ≥ +0.003, nested OOF | +0.00001 | Not adopted: the base was already at the optimum |
| City tuning | 10 Dec | Per-city threshold and line shift | ≥ +0.003, nested OOF | +0.0006 (stable shifts in Nairobi and Stellenbosch, none in Freetown) | Not adopted |
| E12 | 10 Dec | DINOv3 ViT-L/16 pretrained on satellite imagery (SAT-493M), 256 px, 20 epochs | Trio + E12 ≥ trio + 0.003 in V1 on the plateau 0.15–0.20, with TTA | Best epoch 14 (overfits after); trio + E12 **+0.0069 to +0.0090** with TTA | **Passed**, but only fold 0 was ever trained (folds 1–4 were prepared for the quota refresh of 11 Dec but never launched before the deadline) |
| E14 | 10 Dec | Second head predicting a thin soft centre line (Gaussian, σ = 1 px); inference on the mix of both maps | ≥ E04 + 0.003 in V1 | — | Implemented and tested on CPU, **never run** |
| E15 | 10 Dec | No city sampling weights (Freetown is 92 % of test) | ≥ E04 + 0.003 in V1 | — | Implemented, **never run** |
| E16 | 10 Dec | E12 with an ImageNet ResNet-34 as the full-resolution branch | ≥ E12 + 0.003 in V1 | — | Implemented, **never run** |

### Details of selected experiments

**E06 / E07 / E04 trio and folds (7–8 Dec).** Per-fold F1 mix at thr 0.05: ResNet 0.471 ± 0.013, ConvNeXt
0.470 ± 0.010, ResNet + ConvNeXt 0.485 ± 0.012; the ensemble beat both encoders in all 5 folds. DINOv2 folds 1–4
best F1 mix 0.465 / 0.475 / 0.475 / 0.495.

**TTA (8 Dec).** All 15 checkpoints were checked (encoder, fold, epoch) and reproduced the validation
probabilities saved by their training run exactly (difference 0.0). OOF combined~ at thr 0.05, without → with TTA:
ResNet 0.4775 → 0.4890, ConvNeXt 0.4723 → 0.4945, DINOv2 0.4896 → 0.5026, trio 0.5015 → 0.5046.

**E10 (SpaceNet 3).** 65,489 tiles of 256 px at our scale were prepared in a CPU kernel from the public bucket
(Khartoum 5,898, Shanghai 31,838, Las Vegas 27,753), with the provenance of all 2,473 source files recorded.
Per city at the best threshold, F1 went up in Freetown (0.485 vs 0.483) and Stellenbosch (0.580 vs 0.548) but
down in Nairobi (0.536 vs 0.562): no net gain.

**E11 (input ×2).** The first run was stopped by its own time guard: the first validation (epoch 2) took 1,433 s.
From then on every run validates first at epoch 4.

**E12 (DINOv3 SAT-493M).** Training took 336 s per epoch on a T4 (2.11 h GPU in total). Val F1 mix 0.4916 at
epoch 14 (DINOv2 0.4896), falling to 0.4844 at epoch 20. Fold 0, V1, with the max < 0.4 rule:

| Threshold | 0.15 | 0.175 | 0.20 |
| --- | --- | --- | --- |
| Trio, TTA | 0.5727 | 0.5726 | 0.5723 |
| Trio + E12, TTA | 0.5797 | 0.5814 | 0.5813 |
| Gain | +0.0069 | +0.0088 | +0.0090 |

Without TTA, E12 alone scored 0.5546 at thr 0.05 against 0.5499 for DINOv2: the first single model to beat the
previous best encoder, and the first ensemble member to add more than +0.003.

## 4. The V1 finding (10 Dec)

Our combined~ skipped tiles where both the truth and the prediction are empty, because APLS and TOPO are
undefined there (V0). Scoring those tiles as perfect (1 in APLS and TOPO; V1) matches the
public leaderboard far better:

| Submission | V0 (OOF) | V1 (OOF) | Public |
| --- | --- | --- | --- |
| g: trio + TTA, thr 0.15 | 0.5153 | 0.5589 | 0.5542 |
| f: trio + TTA, thr 0.10 | 0.5124 | 0.5539 | 0.5540 |
| ResNet-34, thr 0.05 (E04 family) | 0.4775 | 0.5240 | 0.5045 |

V1 then predicted the effect of the empty-tile rule: +0.0064 expected, +0.0054 observed on the public leaderboard
(h → i). Under V0 the same rule looked worthless (+0.0027): **a local metric that ignores correctly empty tiles
undervalues everything that empties tiles.**

Tile groups (OOF trio + TTA, thr 0.15): truth empty / prediction empty 1,389; truth empty / prediction with lines
330; truth with roads / prediction empty 476; both with lines 5,051. V1 oracles: fixing all false-positive tiles
would add +0.026, recovering all missed tiles +0.048.

## 5. Submissions

All 14 submissions, in upload order. "Fold 0" models were trained on 80 % of the training tiles; "5f" means the
mean of the 5 fold models.

| # | Zindi ID | File | Content | Public |
| --- | --- | --- | --- | --- |
| 1 | — | E00 | Official starter | 0.18739 |
| 2 | — | smoke | ResNet-34 U-Net, short smoke run | 0.44037 |
| 3 | — | E04, thr 0.20 | ResNet-34 U-Net fold 0 | 0.49445 |
| 4 | — | e04_t005 | Same, thr 0.05 | 0.50451 |
| 5 | 1j3bUHNh | e08_t005 | E04 + E07 (ResNet + ConvNeXt, fold 0), thr 0.05 | 0.51964 |
| 6 | XFbX2ZAg | e08_t025 | Same, thr 0.25 (the local optimum) | 0.51636 |
| 7 | Z6vxk3Cu | sub_b | ResNet 5f + ConvNeXt 5f + DINOv2 fold 0, thr 0.05 | 0.53626 |
| 8 | ReqaLbLa | sub_a | ResNet 5f + ConvNeXt 5f, thr 0.05 | 0.53134 |
| 9 | Qcp53Gmo | sub_c | ResNet 5f + ConvNeXt 5f + DINOv2 5f (trio), thr 0.05 | 0.53595 |
| 10 | 3emipNeM | sub_f | Trio + 8-way TTA, thr 0.10 | 0.55397 |
| 11 | X7xxZxbK | sub_g | Trio + TTA, thr 0.15 | 0.55420 |
| 12 | MoCeNo1V | sub_h | Trio + TTA + E10 and E11 fold 0 (TTA), thr 0.175 | 0.55500 |
| 13 | tghXDpfX | sub_i | sub_h + "empty if max probability < 0.4", thr 0.15 | 0.56038 |
| 14 | sz91JxUe | sub_k | Trio + TTA + E12 (DINOv3) fold 0 without TTA, "empty if max probability < 0.4", thr 0.15 | **0.56726** |

Two observations: twice the lower threshold beat the local optimum on the public leaderboard (E04 0.05 vs 0.20,
e08 0.05 vs 0.25), which led to the rule "thr 0.05 without TTA"; and adding a single fold of DINOv2 (sub_b)
scored as well as all five folds (sub_c), a difference within noise.

The two submissions selected for the private leaderboard were 13 and 14. Their CSV files, downloaded from Zindi, are
identical to the local `sub_i` and `sub_k`, and both were rebuilt byte for byte from the saved probabilities.

- Submission 13 (`sub_i`, includes E10, trained with SpaceNet 3): private 0.53277.
- Submission 14 (`sub_k`, includes E12, DINOv3), the official result: private **0.53698**, rank **186** (subject to Zindi's review
  until 3 January 2027).
- Public → private drop of the final submission: 0.56726 → 0.53698 (−0.030); top of the leaderboard: −0.001
  to −0.039.

## 6. Compute

All training ran on Kaggle (one Tesla T4 per session, 30 h of GPU per week, at most 2 sessions at once).
Recorded GPU time per run: ConvNeXt fold 0 1.59 h; DINOv2 folds 1–4 7.60 h; TTA kernels 0.60 + 0.81 + 0.29 h;
E09 0.99 h; E10 1.93 h; E11 1.84 h (plus a stopped first attempt); E12 2.11 h; E12 TTA 0.25 h (TTA part).
Recorded total ≥ 18 h.

**Total GPU time, estimate ≈ 32 h.** From the Kaggle quota counter (API `timeUsed`, checked after runs), over
three quota windows:
- the week before: 3.14 h used on 5 Dec (smoke run, E04, the probabilities kernel and the first E06 attempt,
  stopped by the time guard);
- 23.7 h used by 8 Dec 14:58 (6 Dec: 0.1 h used, so this covers E07, E06, the folds, TTA, E09 and E10);
- after the next reset, 4.6 h by 10 Dec after E12 (E11, its stopped first attempt, the E10/E11 TTA kernel and
  E12), plus the E12 TTA kernel (0.25 h).

That gives ≈ 31.7 h.

Measured T4 training time per epoch (361 batches of 16): ConvNeXt-S 112 s, DINOv2-S at
448 px 359 s, DINOv3-L at 256 px 336 s.

## 7. Prepared but not run

On 10 Dec the code and kernels for E14, E15, E16 and for DINOv3 folds 1–4 (14 epochs, two kernels in parallel)
were implemented and tested on CPU (unit tests, smoke training, checkpoint reload through the TTA loader), ready
for the weekly quota refresh. They were never launched before the deadline. With E12 having passed its rule,
DINOv3 on all 5 folds with TTA was the most promising unused step.
