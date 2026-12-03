from pathlib import Path
from typing import Dict, Tuple

import torch
from PIL import Image

try:
    from model import CLASS_NAMES, DualBranchForensics
    from dataset import fft_magnitude
except ImportError:
    from .model import CLASS_NAMES, DualBranchForensics
    from .dataset import fft_magnitude


def load_model(checkpoint_path: str = "checkpoints/dual_branch_forensics.pt",
               device: str = None):
    selected = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train the model with src/train.py first."
        )
    payload = torch.load(path, map_location=selected, weights_only=False)
    model = DualBranchForensics(num_classes=3, pretrained=False)
    model.load_state_dict(payload["model_state"])
    model.to(selected)
    model.eval()
    return model, selected


def predict_image(image: Image.Image, model: torch.nn.Module, device: torch.device,
                  spatial_transform) -> Tuple[Dict[str, float], str, float]:
    rgb = image.convert("RGB")
    spatial = spatial_transform(rgb).unsqueeze(0).to(device)
    frequency = fft_magnitude(rgb).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(spatial, frequency)
        probabilities = torch.softmax(logits, dim=1)[0].cpu()

    scores = {name: float(probabilities[i]) for i, name in enumerate(CLASS_NAMES)}
    predicted_index = int(probabilities.argmax().item())
    predicted_name = CLASS_NAMES[predicted_index]
    confidence = float(probabilities[predicted_index])
    return scores, predicted_name, confidence
