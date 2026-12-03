import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


CLASS_NAMES = ("REAL", "AI-GENERATED", "MANIPULATED")


def normalize_class_name(name: str) -> str:
    key = name.lower().strip().replace(" ", "-").replace("_", "-")
    if key in {"real", "authentic", "original"}:
        return "REAL"
    if key in {"ai-generated", "ai", "synthetic", "diffusion", "fake-ai", "generated"}:
        return "AI-GENERATED"
    if key in {"manipulated", "face-swap", "faceswap", "deepfake", "forged", "tampered"}:
        return "MANIPULATED"
    raise ValueError(f"Unknown class directory: {name}")


def fft_magnitude(image: Image.Image, size: int = 224) -> torch.Tensor:
    rgb = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    rgb = rgb / 255.0
    spectrum = np.fft.fft2(rgb, axes=(0, 1))
    magnitude = np.log1p(np.abs(np.fft.fftshift(spectrum, axes=(0, 1))))
    magnitude = np.transpose(magnitude, (2, 0, 1))
    for channel in range(3):
        ch = magnitude[channel]
        denom = float(ch.max() - ch.min())
        magnitude[channel] = (ch - ch.min()) / (denom + 1e-8)
    return torch.from_numpy(magnitude.astype(np.float32))


class DualBranchDataset(Dataset):
    def __init__(self, root: str, augment: bool = False):
        self.root = Path(root)
        self.augment = augment
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.root}")

        self.class_to_index: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
        self.samples = []
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        for class_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            try:
                class_name = normalize_class_name(class_dir.name)
            except ValueError:
                continue
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.is_file() and image_path.suffix.lower() in extensions:
                    self.samples.append((image_path, self.class_to_index[class_name]))

        if not self.samples:
            raise RuntimeError(f"No supported images found under {self.root}")

        spatial_ops = [transforms.Resize((224, 224))]
        if self.augment:
            spatial_ops.append(transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1))
        spatial_ops.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.spatial_transform = transforms.Compose(spatial_ops)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as source:
            rgb = source.convert("RGB")
            if self.augment and random.random() < 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            spatial = self.spatial_transform(rgb)
            frequency = fft_magnitude(rgb)
        return spatial, frequency, label
