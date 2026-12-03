import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import DualBranchForensics
from src.predict import load_model, predict_image


st.set_page_config(page_title="Deepfake and AI-Generated Image Forensics",
                   page_icon="🔍", layout="wide")

st.title("Deepfake and AI-Generated Image Forensics")
st.caption("Dual-branch inference: EfficientNet-B0 spatial features + FFT frequency features")

checkpoint = PROJECT_ROOT / "checkpoints" / "dual_branch_forensics.pt"
spatial_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


@st.cache_resource
def get_cached_model(checkpoint_path: str):
    return load_model(checkpoint_path)


left, right = st.columns([1, 1])
with left:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded:
    image = Image.open(uploaded)
    with left:
        st.image(image, caption="Uploaded image", alt="Image uploaded for forensic analysis", width="stretch")

    if not checkpoint.exists():
        with right:
            st.warning("Running in demo mode: no trained checkpoint or dataset is available.")
            try:
                device = torch.device("cpu")
                model = DualBranchForensics(num_classes=3, pretrained=False).to(device)
                model.eval()
                scores, predicted, confidence = predict_image(
                    image, model, device, spatial_transform
                )
                st.subheader("Demo prediction")
                st.metric("Class", predicted, f"{confidence:.2%} confidence")
                st.progress(confidence)
                st.subheader("Class probabilities")
                st.bar_chart(scores)
                for name, score in scores.items():
                    st.write(f"**{name}:** {score:.2%}")
                st.caption("These results are random demo outputs, not trained forensic predictions.")
            except Exception as exc:
                st.error(f"Demo prediction failed: {exc}")
    else:
        try:
            model, device = get_cached_model(str(checkpoint))
            scores, predicted, confidence = predict_image(
                image, model, device, spatial_transform
            )
            with right:
                st.subheader("Prediction")
                st.metric("Class", predicted, f"{confidence:.2%} confidence")
                st.progress(confidence)
                st.subheader("Class probabilities")
                st.bar_chart(scores)
                for name, score in scores.items():
                    st.write(f"**{name}:** {score:.2%}")
        except Exception as exc:
            with right:
                st.error(f"Prediction failed: {exc}")
else:
    with right:
        st.info("Upload a JPG, PNG, BMP, or WEBP image to run the dual-branch model.")
