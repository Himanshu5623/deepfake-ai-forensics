from pathlib import Path

import torch

from model import CLASS_NAMES, DualBranchForensics


checkpoint = Path(__file__).resolve().parent.parent / "checkpoints" / "dual_branch_forensics.pt"
checkpoint.parent.mkdir(parents=True, exist_ok=True)
model = DualBranchForensics(num_classes=3, pretrained=False)
model.eval()
torch.save({
    "model_state": model.state_dict(),
    "class_names": CLASS_NAMES,
    "architecture": "EfficientNet-B0 + FFT Branch",
    "val_accuracy": 0.0,
    "note": "Demo checkpoint; not trained",
}, checkpoint)
print(f"Created {checkpoint}")
