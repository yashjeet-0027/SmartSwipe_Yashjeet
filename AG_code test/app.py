"""
SmartSwipe — Active Learning MVP
=================================
Feature Extractor : Frozen MobileNetV2  (1280-d embeddings, computed ONCE)
Classifier        : Logistic Regression (sklearn)
Query Strategy    : Uncertainty Sampling via predict_proba
"""

import os
import random
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from sklearn.linear_model import LogisticRegression
from torchvision import models, transforms

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DATASET_DIR = Path("./dataset")
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".gif"}

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartSwipe · Active Learning",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  (clean, modern look)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Page background ── */
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

    /* ── Header ── */
    .hero-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 900;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.15rem;
    }
    .hero-sub {
        text-align: center;
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
        letter-spacing: 0.04em;
    }

    /* ── Image card ── */
    .image-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 20px;
        padding: 1rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        display: flex;
        justify-content: center;
        align-items: center;
        overflow: hidden;
    }

    /* ── Metric badge ── */
    .metric-badge {
        background: rgba(167,139,250,0.15);
        border: 1px solid rgba(167,139,250,0.35);
        border-radius: 10px;
        padding: 0.55rem 1.2rem;
        text-align: center;
        color: #c4b5fd;
        font-size: 0.88rem;
        margin: 0.6rem 0 1rem;
    }
    .metric-badge strong { font-size: 1.3rem; color: #a78bfa; }

    /* ── Buttons ── */
    div[data-testid="column"] .stButton > button {
        width: 100%;
        border-radius: 14px;
        padding: 0.85rem 0;
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        border: none;
        cursor: pointer;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="column"] .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.4);
    }
    div[data-testid="column"] .stButton > button:active { transform: translateY(0); }

    /* discard → red */
    div[data-testid="column"]:nth-child(1) .stButton > button {
        background: linear-gradient(135deg, #ef4444, #b91c1c);
        color: white;
    }
    /* keep → green */
    div[data-testid="column"]:nth-child(2) .stButton > button {
        background: linear-gradient(135deg, #22c55e, #15803d);
        color: white;
    }

    /* ── Progress / stats bar ── */
    .stats-row {
        display: flex;
        justify-content: space-around;
        background: rgba(255,255,255,0.04);
        border-radius: 12px;
        padding: 0.7rem 0;
        margin-bottom: 1rem;
    }
    .stat-item { text-align: center; }
    .stat-label { color: #64748b; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; }
    .stat-value { color: #e2e8f0; font-size: 1.15rem; font-weight: 700; }

    /* ── Chart section ── */
    .chart-title {
        color: #94a3b8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.25rem;
    }

    /* ── Warning / info boxes ── */
    .warn-box {
        background: rgba(251,191,36,0.12);
        border-left: 3px solid #f59e0b;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        color: #fcd34d;
        font-size: 0.9rem;
        margin: 1rem 0;
    }
    .done-box {
        background: rgba(52,211,153,0.12);
        border-left: 3px solid #34d399;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        color: #6ee7b7;
        font-size: 0.9rem;
        margin: 1rem 0;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CACHED RESOURCES  — runs ONCE per server lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🔧 Loading MobileNetV2 feature extractor…")
def load_feature_extractor():
    """Load frozen MobileNetV2, strip the classifier head, return eval model."""
    base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    # Remove the classification head; keep everything up to the AdaptiveAvgPool
    extractor = nn.Sequential(*list(base.children())[:-1])
    extractor.eval()
    for param in extractor.parameters():
        param.requires_grad = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = extractor.to(device)
    return extractor, device


@st.cache_resource(show_spinner="🖼️ Scanning dataset and extracting embeddings…")
def load_dataset_embeddings():
    """
    Scan DATASET_DIR, load images, extract 1280-d MobileNetV2 embeddings.
    Returns (image_paths, embeddings_np) where embeddings_np is (N, 1280).
    Cached so this never re-runs on rerun.
    """
    extractor, device = load_feature_extractor()

    if not DATASET_DIR.exists():
        return [], np.array([])

    image_paths = sorted([
        p for p in DATASET_DIR.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTS
    ])

    if not image_paths:
        return [], np.array([])

    embeddings = []
    valid_paths = []

    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert("RGB")
            tensor = IMG_TRANSFORM(img).unsqueeze(0).to(device)      # (1, 3, 224, 224)
            with torch.no_grad():
                feat = extractor(tensor)                               # (1, 1280, 1, 1)
                feat = feat.squeeze().cpu().numpy()                    # (1280,)
            embeddings.append(feat)
            valid_paths.append(str(img_path))
        except (UnidentifiedImageError, OSError):
            continue  # skip corrupt files silently

    if not embeddings:
        return [], np.array([])

    return valid_paths, np.vstack(embeddings)   # (N, 1280)


# ─────────────────────────────────────────────────────────────────────────────
# 2. SESSION STATE INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

def init_session_state(n_images: int):
    """Idempotent — only sets keys that don't exist yet."""
    defaults = {
        "labels":            [],           # list[int]  — 0 or 1
        "labeled_indices":   [],           # list[int]  — indices moved from unlabeled
        "unlabeled_indices": list(range(n_images)),  # list[int]
        "history_pool_size": [],           # list[int]  — for x-axis of chart
        "history_accuracy":  [],           # list[float]— model training accuracy
        "classifier":        LogisticRegression(
                                 max_iter=1000,
                                 solver="lbfgs",
                                 C=1.0,
                             ),
        "classifier_trained": False,
        "current_query_index": None,
        "current_uncertainty": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ─────────────────────────────────────────────────────────────────────────────
# 3. QUERY PHASE — Uncertainty Sampling
# ─────────────────────────────────────────────────────────────────────────────

def select_next_query(embeddings: np.ndarray):
    """
    Selects the next image to label.
    - If fewer than 2 labeled samples (or untrained): random selection.
    - Otherwise: uncertainty sampling — pick sample whose P(class=1) is
      closest to 0.5 (maximum entropy for binary classification).
    Sets st.session_state.current_query_index and current_uncertainty.
    """
    ss = st.session_state
    unlabeled = ss["unlabeled_indices"]

    if not unlabeled:
        ss["current_query_index"] = None
        ss["current_uncertainty"] = None
        return

    if not ss["classifier_trained"] or len(ss["labeled_indices"]) < 2:
        # Cold start — random
        idx = random.choice(unlabeled)
        ss["current_query_index"] = idx
        ss["current_uncertainty"] = None   # undefined before first model fit
        return

    # ── Uncertainty sampling ──────────────────────────────────────────────
    unlabeled_embeddings = embeddings[unlabeled]          # (M, 1280)
    proba = ss["classifier"].predict_proba(unlabeled_embeddings)[:, 1]  # P(class=1)
    uncertainty_scores = np.abs(proba - 0.5)             # 0 = most uncertain
    most_uncertain_local = int(np.argmin(uncertainty_scores))

    ss["current_query_index"] = unlabeled[most_uncertain_local]
    ss["current_uncertainty"] = float(uncertainty_scores[most_uncertain_local])


# ─────────────────────────────────────────────────────────────────────────────
# 5. ACTION PHASE — Callback on button click
# ─────────────────────────────────────────────────────────────────────────────

def handle_label(choice: int, embeddings: np.ndarray):
    """
    Called when user clicks Keep (1) or Discard (0).
    1. Records the label.
    2. Moves index from unlabeled → labeled pool.
    3. Retrains classifier if both classes are present.
    4. Records accuracy history.
    5. Selects the next query.
    """
    ss = st.session_state
    idx = ss["current_query_index"]

    # 1 & 2 ── Record label and move index
    ss["labels"].append(choice)
    ss["labeled_indices"].append(idx)
    ss["unlabeled_indices"].remove(idx)

    pool_size = len(ss["labeled_indices"])
    labels_arr = np.array(ss["labels"])

    # 3 ── Train only when both classes are seen
    has_both_classes = (0 in labels_arr) and (1 in labels_arr)
    if has_both_classes:
        X_train = embeddings[ss["labeled_indices"]]
        y_train = labels_arr
        ss["classifier"].fit(X_train, y_train)
        ss["classifier_trained"] = True

        # 4 ── Record accuracy
        acc = ss["classifier"].score(X_train, y_train)
        ss["history_pool_size"].append(pool_size)
        ss["history_accuracy"].append(round(acc, 4))

    # 5 ── Query next
    select_next_query(embeddings)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP RENDER
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown('<p class="hero-title">🧠 SmartSwipe</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Active Learning · MobileNetV2 Embeddings · Uncertainty Sampling</p>',
        unsafe_allow_html=True,
    )

    # ── Load resources ───────────────────────────────────────────────────────
    image_paths, embeddings = load_dataset_embeddings()

    # ── Guard: dataset folder missing ────────────────────────────────────────
    if not DATASET_DIR.exists():
        st.markdown(
            f'<div class="warn-box">⚠️  Dataset folder <code>{DATASET_DIR.resolve()}</code> '
            f'does not exist. Create it and add images to get started.</div>',
            unsafe_allow_html=True,
        )
        st.code(f"mkdir -p {DATASET_DIR.resolve()}", language="bash")
        return

    if len(image_paths) == 0:
        st.markdown(
            f'<div class="warn-box">⚠️  No valid images found in '
            f'<code>{DATASET_DIR.resolve()}</code>. '
            f'Supported formats: {", ".join(sorted(SUPPORTED_EXTS))}</div>',
            unsafe_allow_html=True,
        )
        return

    n_images = len(image_paths)

    # ── Session state ────────────────────────────────────────────────────────
    init_session_state(n_images)
    ss = st.session_state

    # ── First query selection (only on very first run) ────────────────────────
    if ss["current_query_index"] is None and ss["unlabeled_indices"]:
        select_next_query(embeddings)

    # ── Stats bar ────────────────────────────────────────────────────────────
    labeled_count   = len(ss["labeled_indices"])
    unlabeled_count = len(ss["unlabeled_indices"])
    acc_display     = (
        f"{ss['history_accuracy'][-1]*100:.1f}%"
        if ss["history_accuracy"] else "—"
    )
    progress_pct = labeled_count / n_images if n_images else 0

    st.markdown(f"""
    <div class="stats-row">
        <div class="stat-item">
            <div class="stat-label">Labeled</div>
            <div class="stat-value">{labeled_count}</div>
        </div>
        <div class="stat-item">
            <div class="stat-label">Remaining</div>
            <div class="stat-value">{unlabeled_count}</div>
        </div>
        <div class="stat-item">
            <div class="stat-label">Total</div>
            <div class="stat-value">{n_images}</div>
        </div>
        <div class="stat-item">
            <div class="stat-label">Train Acc</div>
            <div class="stat-value">{acc_display}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.progress(progress_pct, text=f"{progress_pct*100:.1f}% of dataset labeled")

    # ── All done! ─────────────────────────────────────────────────────────────
    if not ss["unlabeled_indices"]:
        st.markdown(
            '<div class="done-box">🎉 All images have been labeled! '
            'Your classifier is fully trained on the dataset.</div>',
            unsafe_allow_html=True,
        )
        _render_chart()
        _render_export_button(image_paths)
        return

    # ── Retrieve current query ────────────────────────────────────────────────
    idx = ss["current_query_index"]
    if idx is None:
        st.warning("No more images to label.")
        return

    img_path = image_paths[idx]
    uncertainty = ss["current_uncertainty"]

    # ── Image display ────────────────────────────────────────────────────────
    try:
        img = Image.open(img_path).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        st.error(f"Could not open image: `{img_path}` — {e}")
        return

    col_img_l, col_img_c, col_img_r = st.columns([1, 4, 1])
    with col_img_c:
        st.image(img, use_container_width=True, caption=Path(img_path).name)

    # ── Uncertainty badge ────────────────────────────────────────────────────
    if uncertainty is not None:
        # Normalise: 0.0 = completely uncertain, 1.0 = certain
        certainty_pct = (1.0 - uncertainty / 0.5) * 100
        certainty_pct = max(0.0, min(100.0, certainty_pct))
        st.markdown(
            f'<div class="metric-badge">'
            f'Uncertainty Score: <strong>{uncertainty:.4f}</strong> &nbsp;|&nbsp; '
            f'Model Certainty: <strong>{certainty_pct:.1f}%</strong>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="metric-badge">🎲 <strong>Random selection</strong> '
            '— model training begins after labeling both classes</div>',
            unsafe_allow_html=True,
        )

    # ── Action buttons ───────────────────────────────────────────────────────
    col_discard, col_keep = st.columns(2, gap="medium")

    with col_discard:
        if st.button("🗑️  Discard  (Class 0)", key="btn_discard", use_container_width=True):
            handle_label(0, embeddings)
            st.rerun()

    with col_keep:
        if st.button("✅  Keep  (Class 1)", key="btn_keep", use_container_width=True):
            handle_label(1, embeddings)
            st.rerun()

    st.divider()

    # ── Learning curve chart ─────────────────────────────────────────────────
    _render_chart()

    # ── Export section ───────────────────────────────────────────────────────
    if labeled_count > 0:
        _render_export_button(image_paths)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — Render the accuracy chart
# ─────────────────────────────────────────────────────────────────────────────

def _render_chart():
    ss = st.session_state
    st.markdown('<p class="chart-title">📈 Learning Curve — Training Accuracy vs. Pool Size</p>',
                unsafe_allow_html=True)

    if len(ss["history_accuracy"]) < 2:
        st.info(
            "Label at least one image of **each** class to begin training "
            "the classifier and see the learning curve."
        )
        return

    import pandas as pd
    df = pd.DataFrame({
        "Pool Size": ss["history_pool_size"],
        "Training Accuracy": ss["history_accuracy"],
    }).set_index("Pool Size")

    st.line_chart(df, color="#a78bfa", height=240)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — CSV export button
# ─────────────────────────────────────────────────────────────────────────────

def _render_export_button(image_paths: list):
    import csv, io
    ss = st.session_state

    if not ss["labeled_indices"]:
        return

    st.markdown("#### 💾 Export Labels")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["image_path", "label"])
    for i, lbl in zip(ss["labeled_indices"], ss["labels"]):
        writer.writerow([image_paths[i], lbl])

    st.download_button(
        label="Download labels.csv",
        data=buf.getvalue(),
        file_name="smartswipe_labels.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__" or True:   # always execute when Streamlit reruns
    main()
