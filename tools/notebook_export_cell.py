# Paste this into ONE cell of phase1_exploration.ipynb (VS Code) and run it. It only copies files and prints facts.
# It does not touch the frozen models or the test set.
import hashlib, json, shutil
from pathlib import Path
import torch

CK = Path("checkpoints")
APP_MODELS = Path("brain_tumor_app/models")          # <- change if you put the app folder somewhere else
APP_MODELS.mkdir(parents=True, exist_ok=True)

for name in ["FINAL_segmenter_unet_b8.pt", "FINAL_classifier_resnet18.pt"]:
    src = CK / name
    shutil.copy2(src, APP_MODELS / name)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    obj = torch.load(src, map_location="cpu", weights_only=False)
    print("\n", name, "| sha256", sha[:16], "| python type:", type(obj).__name__)
    if isinstance(obj, dict):
        print("   top-level keys:", list(obj)[:12])
        sd = next((obj[k] for k in ("model_state", "model_state_dict", "state_dict", "model") if k in obj and isinstance(obj[k], dict)), obj)
        tens = [(k, tuple(v.shape)) for k, v in sd.items() if torch.is_tensor(v)]
        print("   tensors:", len(tens), "| first 4:", tens[:4], "| last 2:", tens[-2:])

# Facts about how the models were fed during training (paste this printout back if verify_on_validation.py does not match).
try:
    x, y = next(iter(val_loader))[:2]                 # rename val_loader if your loader has another name
    print("\nsegmenter input batch:", tuple(x.shape), "min", float(x.min()), "max", float(x.max()), "mean", float(x.mean()))
except Exception as e:
    print("\n(skipped batch stats:", e, ")")
print("\nDone. Models copied to", APP_MODELS.resolve())
