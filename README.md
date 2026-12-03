# Deepfake and AI-Generated Image Forensics

A dual-branch PyTorch classifier for 3-class media forensics:

- `REAL`
- `AI-GENERATED`
- `MANIPULATED`

The spatial branch uses EfficientNet-B0. The frequency branch applies a two-dimensional FFT to each RGB channel, log-normalizes the magnitude spectrum, fftshifts low frequencies to the center, and learns artifact features with a compact convolutional network. Branch embeddings are fused before the classification head.

## Data layout

Place images in class directories:

```text
data/
  train/
    real/...
    ai_generated/...
    manipulated/...
  val/
    real/...
    ai_generated/...
    manipulated/...
  test/
    real/...
    ai_generated/...
    manipulated/...
```

Folder names with hyphens are also normalized: `ai-generated`, `manipulated`, `face_swap`, and `faceswap` map to the corresponding classes.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python src/train.py --train-dir data/train --val-dir data/val --epochs 25 --batch-size 16
```

Optional test evaluation:

```bash
python src/train.py --train-dir data/train --val-dir data/val --test-dir data/test --epochs 25
```

Checkpoints are saved in `checkpoints/dual_branch_forensics.pt`.

## Live testing

```bash
streamlit run src/app.py
```

Upload an image in the browser. The interface uses the actual trained dual-branch checkpoint and reports probabilities for all three classes.
