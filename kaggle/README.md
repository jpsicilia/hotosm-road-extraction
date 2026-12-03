# Kaggle workflow

Training runs only on Kaggle (no local CUDA). Everything is private (D1).

1. Commit, then upload the code as the private dataset `pablosicilia/hotosm-roadseg-src`
   (`src/roadseg`, `data/derived/train_mosaic.csv` and a `VERSION` file with the git commit):

   ```bash
   pip install kaggle            # once; token in ~/.kaggle/kaggle.json (chmod 600)
   bash kaggle/upload_src.sh
   ```

2. Generate the notebook. `smoke` runs 2 epochs on the whole fold 0 to catch errors and time an
   epoch; `full` runs 30 epochs.

   ```bash
   python kaggle/make_notebook.py --mode smoke
   kaggle kernels push -p kaggle/notebook
   kaggle kernels status pablosicilia/hotosm-roadseg-train
   kaggle kernels output pablosicilia/hotosm-roadseg-train -p outputs/kaggle
   ```

The notebook uses GPU + **Internet on** (torchvision ResNet-34 ImageNet weights). It symlinks train
and test into `/kaggle/working/zindi`, trains fold 0 of D2, selects the checkpoint and threshold with
buffered F1 (or `SELECT_BY = "combined"`, the approximate 0.5 F1 + 0.3 APLS + 0.2 TOPO), and writes
a validated `/kaggle/working/submission.csv`.
