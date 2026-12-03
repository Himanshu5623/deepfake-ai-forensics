# Optional smoke test. No external dataset is required.
import torch

from model import DualBranchForensics

model = DualBranchForensics(pretrained=False)
spatial = torch.randn(2, 3, 224, 224)
frequency = torch.randn(2, 3, 224, 224)
logits = model(spatial, frequency)
print("Dual-branch output shape:", tuple(logits.shape))
print("Spatial + FFT branches successfully fused")
