import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import MobileNet_V2_Weights
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# BACKBONE LOADING — @st.cache_resource means this runs ONCE and stays in
# memory. Every rerun (every button click) skips this entirely.
# Architecture is identical to your notebook: MobileNetV2, classifier replaced
# with Identity so the output is the raw 1280d feature vector.
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_backbone():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = MobileNet_V2_Weights.DEFAULT
    backbone = models.mobilenet_v2(weights=weights).to(device)
    backbone.classifier = nn.Identity()   # cuts off classification head → (batch, 1280)
    backbone.eval()
    return backbone, device


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE TRANSFORM — must match your notebook exactly.
# MobileNetV2 expects 224×224, ImageNet normalisation.
# ─────────────────────────────────────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
