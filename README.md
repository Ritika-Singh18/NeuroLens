# NeuroLens: leakage-aware brain tumor segmentation, classification and structured reporting

Research prototype (not a medical device).
ABES Engineering College, B.Tech CSE 2026-27.
Repository: https://github.com/Ritika-Singh18/NeuroLens
Dataset: Cheng/Figshare brain tumor dataset (3,064 T1-CE slices, CC BY 4.0), https://doi.org/10.6084/m9.figshare.1512427 (not included here).

## Pipeline
ResNet34 U-Net (threshold 0.5, largest region) -> square crop (margin 1.5, min 48, out 128) -> ResNet18 classifier -> deterministic template report.

## Results (patient-grouped split, seed 42; test evaluated once)
| | Baseline test | Final test |
|---|---|---|
| Dice | 0.765 | 0.814 |
| End-to-end accuracy | 0.907 | 0.943 |
| Macro-F1 | 0.891 | 0.926 |
| Oracle accuracy | 0.929 | 0.973 |

Full numbers with group-bootstrap intervals are in `results/*/results.json`.

## Reproduce
1. `pip install -r requirements.txt` (install torch and torchvision separately, CPU build).
2. Put the dataset `.mat` files in a folder, then build the manifest: `python tools/make_manifest.py` (see its `--help`).
3. Put the frozen weights and `config.json` in `models/` (weights are published under Releases, not in git). SHA-256 of the final weights:
   - segmenter `0a99df89f6124eba745e725c904bf040f624c6b7de094db33a39af84f011098c`
   - classifier `c99f53f05afc...` (full digest in `results/*/results.json`)
4. Evaluate: `python tools/final_eval.py --mat-dir <data> --csv splits/val.csv --out eval_val`
   and once, at the very end, `--csv splits/test.csv --out eval_test --open-test`.
   For the baseline set `MODEL_DIR` to a folder with `FINAL_segmenter_unet_b8.pt` and `FINAL_classifier_resnet18.pt` (no config.json).
5. Run the app: `python -m uvicorn app.main:app --port 8002`.

Software used for the reported numbers: Python 3.12.6, PyTorch 2.14.1 (CPU), NumPy 2.5.2, pandas 3.0.5.
Training: `tools/kaggle_train_v2.ipynb` (Kaggle, 2x T4, about 2 h 11 min).
