import os
import base64
from io import BytesIO
import numpy as np
import streamlit as st
from PIL import Image
from core.active_learner import get_next_batch, compute_confidence
from ui.components import stat_box, confidence_chart


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _tile_image_html(img_path, display_height=200):
    """Return an HTML <img> tag with a resized base64 src for grid tiles.

    The image is thumbnailed to max 400px to keep payloads small, then
    rendered with object-fit:cover so all tiles are uniform height regardless
    of source aspect ratio.
    """
    try:
        img = Image.open(img_path).convert("RGB")
        img.thumbnail((400, 400), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        data = base64.b64encode(buf.getvalue()).decode()
        return (
            f'<img src="data:image/jpeg;base64,{data}" '
            f'style="width:100%;height:{display_height}px;object-fit:cover;'
            f'border-radius:6px;display:block;" />'
        )
    except Exception:
        return (
            f'<div style="width:100%;height:{display_height}px;'
            f'background:#222;border-radius:6px;"></div>'
        )


def _banner_state(has_both, confidence_history):
    """Return (css_class, emoji_title, description) for the three-state banner."""
    if not has_both:
        return ("cold",
                "🔴 Cold Start",
                "Sequential batches until both classes are labeled")

    min_conf = confidence_history[-1] if confidence_history else 0
    batches  = len(confidence_history)

    if min_conf >= 75 and batches >= 2:
        return ("ready",
                "🟢 Ready",
                "Model looks confident — wrap up whenever")
    return ("learning",
            "🟡 Learning",
            "Active learning · selecting diverse uncertain photos")


# ═════════════════════════════════════════════════════════════════════════════
# SCREEN 2 — SWIPING (BATCH-OF-4)
# Shows a 2×2 grid. Each tile has its own Keep/Delete buttons for provisional
# labeling. Once every tile has a decision the user commits the batch with
# "Continue", which writes labels, refits the model once, and loads the next
# diverse batch via k-means.
# ═════════════════════════════════════════════════════════════════════════════
def render_swipe():
    n_total     = len(st.session_state.paths)
    n_labeled   = len(st.session_state.labeled_data)
    n_remaining = len(st.session_state.unlabeled_indices)

    batch_indices      = st.session_state.batch_indices
    batch_labels       = st.session_state.batch_labels
    confidence_history = st.session_state.confidence_history

    # Determine committed model state
    labels_so_far = list(st.session_state.labeled_data.values())
    has_both = (0 in labels_so_far) and (1 in labels_so_far)

    # ── Phase label ───────────────────────────────────────────────────────────
    st.markdown('<div class="phase-label">Step 02 — Swipe to Label</div>',
                unsafe_allow_html=True)

    # ── Three-state banner ────────────────────────────────────────────────────
    b_class, b_title, b_desc = _banner_state(has_both, confidence_history)

    toughest_html = ""
    if has_both and confidence_history:
        toughest_val = int(round(confidence_history[-1]))
        toughest_html = (
            f'<span class="toughest-text">'
            f'Toughest remaining: {toughest_val}%</span>'
        )

    st.markdown(
        f'<div class="state-banner {b_class}">{b_title}</div>{toughest_html}',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="info-text" style="margin-top:0.15rem;">{b_desc}</div>',
        unsafe_allow_html=True,
    )

    # ── Stats row ─────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(stat_box(n_total,     "Total"),     unsafe_allow_html=True)
    with c2:
        st.markdown(stat_box(n_labeled,   "Labeled"),   unsafe_allow_html=True)
    with c3:
        st.markdown(stat_box(n_remaining, "Remaining"), unsafe_allow_html=True)

    # ── Confidence graph ──────────────────────────────────────────────────────
    if confidence_history:
        st.markdown(confidence_chart(confidence_history), unsafe_allow_html=True)

    st.markdown("---")

    # ── 2×2 Batch grid ────────────────────────────────────────────────────────
    if batch_indices:
        n_tiles = len(batch_indices)
        n_rows  = (n_tiles + 1) // 2

        for row in range(n_rows):
            cols = st.columns(2)
            for col_idx in range(2):
                tile_pos = row * 2 + col_idx
                if tile_pos >= n_tiles:
                    continue

                idx      = batch_indices[tile_pos]
                img_path = st.session_state.paths[idx]
                label    = batch_labels.get(idx)

                with cols[col_idx]:
                    # Per-tile buttons (above the image)
                    bl, br = st.columns(2)
                    with bl:
                        st.markdown('<div class="tile-del-btn">',
                                    unsafe_allow_html=True)
                        if st.button("✕  Delete", key=f"tdel_{idx}",
                                     use_container_width=True):
                            st.session_state.batch_labels[idx] = 0
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                    with br:
                        st.markdown('<div class="tile-keep-btn">',
                                    unsafe_allow_html=True)
                        if st.button("✓  Keep", key=f"tkeep_{idx}",
                                     use_container_width=True):
                            st.session_state.batch_labels[idx] = 1
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)

                    # Image tile with color feedback border
                    if label == 1:
                        border = ("border:2px solid #b5ff4d;"
                                  "box-shadow:0 0 15px rgba(181,255,77,0.15);")
                    elif label == 0:
                        border = ("border:2px solid #ff4d4d;"
                                  "box-shadow:0 0 15px rgba(255,77,77,0.15);")
                    else:
                        border = "border:2px solid #222;"

                    tile_img = _tile_image_html(img_path)
                    st.markdown(
                        f'<div style="background:#141414;border-radius:10px;'
                        f'padding:0.4rem;{border}'
                        f'transition:border-color 0.2s,box-shadow 0.2s;'
                        f'margin-bottom:0.3rem;">'
                        f'{tile_img}'
                        f'<div class="filename-text">'
                        f'{os.path.basename(img_path)}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    st.markdown("---")

    # ── Continue button (all tiles must have a decision) ──────────────────────
    all_decided = (
        len(batch_indices) > 0
        and all(idx in batch_labels for idx in batch_indices)
    )

    if all_decided:
        st.markdown('<div class="keep-btn">', unsafe_allow_html=True)
        if st.button("→  Continue", key="btn_continue",
                     use_container_width=True):
            _commit_batch(has_both)
        st.markdown('</div>', unsafe_allow_html=True)
    elif batch_indices:
        remaining_in_batch = sum(
            1 for idx in batch_indices if idx not in batch_labels
        )
        st.markdown(
            f'<div class="info-text">Label all {remaining_in_batch} remaining '
            f'photo{"s" if remaining_in_batch != 1 else ""} to continue</div>',
            unsafe_allow_html=True,
        )

    # ── Finish button (dual stopping criteria) ────────────────────────────────
    min_conf = confidence_history[-1] if confidence_history else 0
    batches_committed = len(confidence_history)
    confidence_ready  = (min_conf >= 75 and batches_committed >= 2 and has_both)
    hard_floor        = (n_labeled >= 20)

    if confidence_ready or hard_floor:
        st.markdown("---")
        if confidence_ready:
            if st.button("✓  Model looks confident — wrap up whenever",
                         key="btn_finish", type="primary",
                         use_container_width=True):
                st.session_state.phase = "done"
                st.rerun()
        else:
            if st.button("→  Finish & Auto-classify Remaining",
                         key="btn_finish", use_container_width=True):
                st.session_state.phase = "done"
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# BATCH COMMIT
# Writes provisional labels into labeled_data, updates the unlabeled pool,
# gets the next diverse batch (which refits the model once), and computes
# confidence on the remaining pool.
# ─────────────────────────────────────────────────────────────────────────────
def _commit_batch(had_both_before):
    """Commit current batch labels and advance to the next batch."""
    batch_labels = st.session_state.batch_labels

    # 1. Write provisional labels into labeled_data
    for idx, lbl in batch_labels.items():
        st.session_state.labeled_data[idx] = lbl

    # 2. Remove from unlabeled pool
    st.session_state.unlabeled_indices = np.setdiff1d(
        st.session_state.unlabeled_indices, list(batch_labels.keys()))

    # 3. Get next batch (fits the model once if active mode)
    next_batch = get_next_batch()

    # 4. Compute confidence if model is active and pool is non-empty
    new_labels   = list(st.session_state.labeled_data.values())
    new_has_both = (0 in new_labels) and (1 in new_labels)

    if new_has_both and len(st.session_state.unlabeled_indices) > 0:
        X_unlab = st.session_state.embeddings[
            st.session_state.unlabeled_indices
        ]
        _, min_conf = compute_confidence(st.session_state.model, X_unlab)
        st.session_state.confidence_history.append(min_conf)

    # 5. Advance or transition to done
    if not next_batch:
        st.session_state.phase = "done"
    else:
        st.session_state.batch_indices = next_batch
        st.session_state.batch_labels  = {}

    st.rerun()
