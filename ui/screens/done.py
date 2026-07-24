import os
import streamlit as st
from ui.components import stat_box
from utils.file_ops import move_to_review


# ═════════════════════════════════════════════════════════════════════════════
# SCREEN 3 — DONE / PROCESS
# Auto-classifies any images the user didn't swipe through (using the trained
# classifier). Shows a preview of flagged images. "Process Gallery" moves them
# into <folder>/_smartswipe_review/ using shutil.move.
# Nothing is permanently deleted — user reviews the folder manually.
# ═════════════════════════════════════════════════════════════════════════════
def render_done():
    st.markdown('<div class="phase-label">Step 03 — Review & Process</div>',
                unsafe_allow_html=True)

    labeled_data      = st.session_state.labeled_data
    unlabeled_indices = st.session_state.unlabeled_indices
    labels_so_far     = list(labeled_data.values())
    has_model         = (0 in labels_so_far) and (1 in labels_so_far)

    # Separate user-labeled keeps and deletes
    user_deletes = [idx for idx, lbl in labeled_data.items() if lbl == 0]
    user_keeps   = [idx for idx, lbl in labeled_data.items() if lbl == 1]
    auto_deletes = []
    auto_keeps   = []

    # Auto-classify images the user never swiped
    if has_model and len(unlabeled_indices) > 0:
        X_remaining = st.session_state.embeddings[unlabeled_indices]
        preds       = st.session_state.model.predict(X_remaining)
        for i, idx in enumerate(unlabeled_indices):
            if preds[i] == 0:
                auto_deletes.append(int(idx))
            else:
                auto_keeps.append(int(idx))

    all_deletes = user_deletes + auto_deletes
    all_keeps   = user_keeps   + auto_keeps

    # ── Summary stats ─────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(stat_box(len(all_keeps),   "Keep",            color="#b5ff4d"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(stat_box(len(all_deletes), "To Delete",       color="#ff4d4d"),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(stat_box(len(auto_deletes), "Auto-classified", color="#888"),
                    unsafe_allow_html=True)

    st.markdown("---")

    # ── Preview of flagged images (first 10) ──────────────────────────────────
    if all_deletes:
        st.markdown("**Flagged for deletion** (preview of first 10):")
        preview = all_deletes[:10]
        cols = st.columns(min(5, len(preview)))
        for i, idx in enumerate(preview):
            with cols[i % 5]:
                st.image(st.session_state.paths[idx], use_container_width=True)

    st.markdown("---")

    # ── Process Gallery ───────────────────────────────────────────────────────
    review_folder = os.path.join(st.session_state.folder_path, "_smartswipe_review")
    st.markdown(f"Flagged images will be **moved** (not deleted) to:")
    st.code(review_folder)
    st.markdown(
        '<div class="info-text">You can review and permanently delete from there.</div>',
        unsafe_allow_html=True
    )
    st.markdown("")

    if st.button("⚡  Process Gallery", type="primary", use_container_width=True):
        moved, failed = move_to_review(
            st.session_state.paths, all_deletes, review_folder
        )
        if failed == 0:
            st.success(f"✓ Done. {moved} images moved to review folder.")
        else:
            st.warning(f"Moved {moved} images. {failed} failed — check warnings above.")

    st.markdown("---")

    if st.button("↺  Start Over", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
