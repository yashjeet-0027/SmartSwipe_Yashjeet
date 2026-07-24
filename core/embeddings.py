import os
import glob
import numpy as np
import torch
import streamlit as st
from PIL import Image
from core.backbone import TRANSFORM


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDING EXTRACTION
# Scans the folder, loads every image, runs it through the frozen backbone.
# Returns:  embeddings → np.array (N, 1280)
#           paths      → list of N absolute file paths
# ─────────────────────────────────────────────────────────────────────────────
def extract_embeddings(folder_path, backbone, device):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG", "*.webp")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(folder_path, ext)))
    paths = sorted(set(paths))   # deduplicate, deterministic order

    if not paths:
        return None, None

    embeddings = []
    valid_paths = []
    bar = st.progress(0, text="Extracting features...")

    for i, path in enumerate(paths):
        try:
            img = Image.open(path).convert("RGB")
            tensor = TRANSFORM(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = backbone(tensor)               # (1, 1280)
            embeddings.append(feat.cpu().numpy())
            valid_paths.append(path)
        except Exception:
            pass   # skip corrupt / unreadable files
        bar.progress((i + 1) / len(paths),
                     text=f"Extracting features...  {i+1} / {len(paths)}")

    bar.empty()
    if not embeddings:
        return None, None

    return np.vstack(embeddings), valid_paths   # (N, 1280), list[N]
