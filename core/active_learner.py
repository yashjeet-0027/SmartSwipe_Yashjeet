import numpy as np
import streamlit as st
from sklearn.cluster import KMeans


# ─────────────────────────────────────────────────────────────────────────────
# ACTIVE LEARNING — BATCH SELECTION
# Called once per committed batch. If both classes exist, fits the classifier
# on the labeled set, clusters the unlabeled pool into batch_size clusters via
# k-means, and picks the single most-uncertain point from each cluster.
# This keeps the batch diverse (no near-duplicate burst shots).
# If only one class exists, returns the next sequential indices (cold start).
# ─────────────────────────────────────────────────────────────────────────────
def get_next_batch(batch_size=4):
    """Return a list of indices for the next batch to label.

    Returns:
        list[int] of up to batch_size indices, or [] if pool is exhausted.
    """
    labeled_data = st.session_state.labeled_data
    unlabeled    = st.session_state.unlabeled_indices

    if len(unlabeled) == 0:
        return []

    actual_batch = min(batch_size, len(unlabeled))
    labels_so_far = list(labeled_data.values())
    has_both_classes = (0 in labels_so_far) and (1 in labels_so_far)

    # ── Cold start: sequential fallback until model is usable ────────────────
    if not has_both_classes:
        return [int(x) for x in unlabeled[:actual_batch]]

    # ── Active mode: fit once, cluster, pick most uncertain per cluster ──────
    X_labeled = st.session_state.embeddings[list(labeled_data.keys())]
    y_labeled = np.array(list(labeled_data.values()))
    st.session_state.model.fit(X_labeled, y_labeled)

    X_unlabeled = st.session_state.embeddings[unlabeled]
    probs       = st.session_state.model.predict_proba(X_unlabeled)[:, 1]
    uncertainty = np.abs(probs - 0.5)          # 0 = maximally uncertain

    if actual_batch == 1:
        return [int(unlabeled[np.argmin(uncertainty)])]

    # K-means to diversify the batch
    k = actual_batch
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_unlabeled)

    selected = []
    for c in range(k):
        mask = kmeans.labels_ == c
        cluster_indices = np.where(mask)[0]
        best_in_cluster = cluster_indices[np.argmin(uncertainty[cluster_indices])]
        selected.append(int(unlabeled[best_in_cluster]))

    return selected


# ─────────────────────────────────────────────────────────────────────────────
# CONFIDENCE METRIC
# Per-item: |prob_i − 0.5| × 2 × 100  →  0 = coin-flip, 100 = fully certain.
# Returns the per-item array and the minimum ("toughest remaining photo").
# ─────────────────────────────────────────────────────────────────────────────
def compute_confidence(model, X_unlabeled):
    """Compute confidence for the unlabeled pool.

    Args:
        model:        Fitted classifier with predict_proba().
        X_unlabeled:  np.array of embeddings for the remaining unlabeled pool.

    Returns:
        (confidence_array, min_confidence): per-item confidences and the
        minimum value across the pool (the "toughest remaining photo").
    """
    if len(X_unlabeled) == 0:
        return np.array([]), 100.0

    probs      = model.predict_proba(X_unlabeled)[:, 1]
    confidence = np.abs(probs - 0.5) * 2 * 100
    return confidence, float(np.min(confidence))
