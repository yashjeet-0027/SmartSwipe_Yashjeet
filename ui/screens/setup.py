import os
import numpy as np
import streamlit as st
from core.backbone import load_backbone
from core.embeddings import extract_embeddings
from core.classifier import SmartSwipeClassifier
from core.active_learner import get_next_batch


# ═════════════════════════════════════════════════════════════════════════════
# SCREEN 1 — SETUP
# User enters a folder path. On button click: extract embeddings, store in
# session_state, transition to 'swiping'.
# ═════════════════════════════════════════════════════════════════════════════
def render_setup():
    st.markdown('<div class="phase-label">Step 01 — Load Gallery</div>',
                unsafe_allow_html=True)
    st.markdown(
        "Point SmartSwipe at a folder of images. Features are extracted once — "
        "every swipe after that is instant."
    )
    st.markdown("")

    folder_path = st.text_input(
        "Folder path",
        value=st.session_state.folder_path,
        placeholder="/path/to/your/photos"
    )

    if st.button("⚡  Load & Precompute", type="primary", use_container_width=True):
        if not folder_path or not os.path.isdir(folder_path):
            st.error("Path not found. Please enter a valid directory.")
        else:
            backbone, device = load_backbone()
            with st.spinner("Loading backbone..."):
                embeddings, paths = extract_embeddings(folder_path, backbone, device)

            if embeddings is None or len(paths) < 5:
                st.error("Found fewer than 5 readable images. Point to a larger folder.")
            else:
                st.session_state.embeddings        = embeddings
                st.session_state.paths             = paths
                st.session_state.folder_path       = folder_path
                st.session_state.unlabeled_indices = np.arange(len(paths))
                st.session_state.labeled_data      = {}
                st.session_state.model             = SmartSwipeClassifier()
                # ── Batch-of-4 state ──
                st.session_state.batch_indices      = get_next_batch()
                st.session_state.batch_labels       = {}
                st.session_state.confidence_history = []
                st.session_state.phase             = "swiping"
                st.rerun()
