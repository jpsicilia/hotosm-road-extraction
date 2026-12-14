# Kaggle workflow

Training runs only on Kaggle notebooks (one T4 GPU per session); the development machine has no CUDA.
The notebooks are **generated**, not versioned: `kaggle/notebook*/` is in `.gitignore`. Regenerate any of them with

```bash
python kaggle/make_notebook.py --mode <mode>
```

which writes the notebook and its `kernel-metadata.json` to `kaggle/notebook_<mode>/` (`kaggle/notebook/` for
`smoke` and `full`, `kaggle/notebook_spacenet/` for `spacenet_prep`). Before the first run, set `OWNER` and the
data dataset slugs in `make_notebook.py` and the dataset id in `upload_src.sh` to your own Kaggle account (see
"Reproducing" in the main README). The competition data is not redistributed: upload it yourself as private
Kaggle datasets.

## Steps

1. Commit, then upload the code as a private Kaggle dataset `<OWNER>/hotosm-roadseg-src`: `src/roadseg`,
   `data/derived/train_mosaic.csv` and a `VERSION` file with the git commit.

   ```bash
   pip install kaggle            # once; API token in ~/.kaggle/ (chmod 600), never committed
   bash kaggle/upload_src.sh
   ```

2. Generate, push and follow a kernel:

   ```bash
   python kaggle/make_notebook.py --mode smoke
   kaggle kernels push -p kaggle/notebook
   kaggle kernels status <OWNER>/hotosm-roadseg-train
   kaggle kernels output <OWNER>/hotosm-roadseg-train -p outputs/kaggle
   ```

Notebooks use GPU and Internet on, to download the pretrained weights. They symlink train and test into
`/kaggle/working/zindi`, check the image count and the fold partition, log the code version, train, and save
validation and test probabilities.

## Checks

`kaggle/checks/dinov3_download_check.ipynb` is a CPU-only notebook, written by hand and not generated. It ran on
10 Dec before DINOv3 was used. Inside the Kaggle session it removes every Hugging Face credential, then downloads
`timm/vit_large_patch16_dinov3.sat493m` with `token=False` and records the repo revision, the `gated` flag, the
file sizes, the SHA-256 of the weights and a copy of the DINOv3 `LICENSE.md`. Result: `gated=False`,
`model.safetensors` 1,212,347,640 bytes, SHA-256 `8d18337f766102f951ac0ca543a22536f58caeb6b6c33cfef73326f866791286`,
revision `ce148bd5ed3de1eb75ebdccafcb2c280bb3e8f7c`. Meta's own repo (`facebook/dinov3-vitl16-pretrain-sat493m`)
is gated; the timm copy is not.

## Modes

Kernel names are `<OWNER>/hotosm-roadseg-<mode>`, with `_` replaced by `-` (`smoke` and `full` use
`hotosm-roadseg-train`, `spacenet_prep` uses `hotosm-roadseg-spacenet`).

| Mode | What it runs |
| --- | --- |
| `smoke` | ResNet-34 U-Net, fold 0, 2 epochs: catches errors and times an epoch |
| `full` | ResNet-34 U-Net, fold 0, 30 epochs (E04) |
| `probs` | No training: validation and test probabilities from the `train` kernel's checkpoint |
| `convnext` | ConvNeXt-Small U-Net, fold 0 (E07) |
| `dinov2` | DINOv2 ViT-S/14 at 448 px, fold 0 (E06) |
| `orient` | ResNet-34 + road-orientation head, fold 0 (E09) |
| `spacenet_prep` | CPU only: SpaceNet 3 tiles for E10 |
| `e10` | DINOv2 + SpaceNet 3 tiles in each batch, fold 0 (E10) |
| `e11` | ResNet-34 with the input upscaled ×2, fold 0 (E11) |
| `e12`, `e12_b` | DINOv3 ViT-L/16 SAT-493M at 256 px, fold 0 (E12; `e12_b` is the same run in a new kernel) |
| `e14` | ResNet-34 + soft centre-line head, fold 0 (E14, never run) |
| `e15` | ResNet-34 without city sampling weights, fold 0 (E15, never run) |
| `e16` | DINOv3 + ResNet-34 full-resolution branch, fold 0 (E16, never run) |
| `folds_resnet34`, `folds_convnext`, `folds_dinov2` | Folds 1–4 of each encoder, one after another, under a time budget |
| `folds_dinov3_a`, `folds_dinov3_b` | DINOv3 folds 1–2 and 3–4, in two kernels (never run) |
| `tta_rc` | 8-way TTA of the ResNet-34 and ConvNeXt fold models |
| `tta_dinov2`, `tta_dinov2_b` | 8-way TTA of the DINOv2 fold models (`_b`: same notebook, new kernel) |
| `tta_e10_e11` | Fold-0 TTA of E10 and E11 |
| `tta_e12` | Fold-0 TTA of E12 |
| `timing`, `timing_dinov3`, `timing_dinov2_large` | GPU timing benchmarks (ResNet-34 / DINOv2-S / ConvNeXt-S; DINOv3-L; DINOv2-B and -L) |

The TTA and `probs` modes read the outputs of earlier kernels, so run the corresponding training kernels first.
The TTA kernels check that each checkpoint reproduces its saved validation probabilities.
