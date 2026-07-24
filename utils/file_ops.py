import os
import shutil
import streamlit as st


# ─────────────────────────────────────────────────────────────────────────────
# FILE OPERATIONS
# ─────────────────────────────────────────────────────────────────────────────
def move_to_review(paths, all_deletes, review_folder):
    """Move flagged images into review_folder.

    Args:
        paths:         Full list of image paths indexed by dataset index.
        all_deletes:   List of integer indices to move.
        review_folder: Destination directory (created if absent).

    Returns:
        (moved, failed): counts of successfully moved and failed files.
    """
    os.makedirs(review_folder, exist_ok=True)
    moved, failed = 0, 0
    for idx in all_deletes:
        src = paths[idx]
        dst = os.path.join(review_folder, os.path.basename(src))
        try:
            shutil.move(src, dst)
            moved += 1
        except Exception as e:
            st.warning(f"Could not move {os.path.basename(src)}: {e}")
            failed += 1
    return moved, failed
