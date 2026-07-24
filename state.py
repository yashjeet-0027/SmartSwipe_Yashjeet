import streamlit as st
from core.classifier import SmartSwipeClassifier


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# Every key is guarded with `if key not in st.session_state` so it only runs
# on the very first load. Every subsequent rerun (button click) skips this
# and the stored values are preserved.
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "phase":              "setup",              # 'setup' | 'swiping' | 'done'
    "embeddings":         None,                 # np.array (N, 1280)
    "paths":              None,                 # list of N file paths
    "labeled_data":       {},                   # {index: 0 or 1}
    "unlabeled_indices":  None,                 # np.array of remaining indices
    "model":              SmartSwipeClassifier(),
    "current_idx":        None,                 # legacy — kept for compat
    "folder_path":        "",
    # ── Batch-of-4 state (Dispatch 2) ──
    "batch_indices":      [],                   # list of indices in current batch
    "batch_labels":       {},                   # {idx: 0|1} provisional per-tile
    "confidence_history": [],                   # min-confidence after each active batch
}


def init_state():
    """Seed session state with defaults on first load only."""
    for key, val in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = val
