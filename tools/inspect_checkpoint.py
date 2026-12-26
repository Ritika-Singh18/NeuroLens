"""Print what is inside a checkpoint (names and shapes). Use it when the app says a checkpoint does not match.

    python tools/inspect_checkpoint.py models/FINAL_segmenter_unet_b8.pt
"""
import sys

import torch

obj = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("type:", type(obj).__name__)
if isinstance(obj, dict):
    print("top-level keys:", list(obj)[:20])
    for k in ("model_state", "model_state_dict", "state_dict", "model"):
        if k in obj and isinstance(obj[k], dict):
            obj = obj[k]
            print("using", k)
            break
if isinstance(obj, dict):
    tensors = {k: v for k, v in obj.items() if torch.is_tensor(v)}
    print("tensors:", len(tensors), " parameters:", sum(v.numel() for k, v in tensors.items() if "num_batches" not in k))
    for k, v in list(tensors.items())[:200]:
        print(f"{k:60s} {tuple(v.shape)}")
