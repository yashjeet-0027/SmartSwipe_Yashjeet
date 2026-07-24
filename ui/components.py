import streamlit as st


# ─────────────────────────────────────────────────────────────────────────────
# REUSABLE UI COMPONENTS
# Helper functions that eliminate the inline HTML duplication across screens.
# ─────────────────────────────────────────────────────────────────────────────

def stat_box(number, label, color=None):
    """Render a .stat-box div and return the HTML string.

    Args:
        number: The large metric value to display.
        label:  The small label beneath the number.
        color:  Optional CSS colour string for the number (e.g. '#b5ff4d').
                When None the default stylesheet colour (#f0ede8) is used.

    Returns:
        HTML string suitable for st.markdown(..., unsafe_allow_html=True).
    """
    number_style = f' style="color:{color};"' if color else ""
    return (
        f'<div class="stat-box">'
        f'<div class="stat-number"{number_style}>{number}</div>'
        f'<div class="stat-label">{label}</div>'
        f'</div>'
    )


def prob_labels(keep_pct, del_pct):
    """Return the keep and delete probability label HTML strings.

    Args:
        keep_pct: Integer percentage for Keep.
        del_pct:  Integer percentage for Delete.

    Returns:
        (keep_html, delete_html) tuple of HTML strings.
    """
    keep_html = f'<div class="prob-label-keep">KEEP {keep_pct}%</div>'
    del_html  = f'<div class="prob-label-delete">DELETE {del_pct}%</div>'
    return keep_html, del_html


def confidence_chart(history):
    """Render a small SVG area chart of confidence history.

    Plots the "toughest remaining photo" confidence (0–100%) after each
    committed active-mode batch. Accent green filled gradient under the line,
    dark background, ~80px tall.

    Args:
        history: list of float — min-confidence values per batch.

    Returns:
        HTML string suitable for st.markdown(..., unsafe_allow_html=True).
        Empty string if history is empty.
    """
    if not history:
        return ""

    w, h = 400, 80
    pad_x, pad_y = 20, 8
    inner_w = w - 2 * pad_x
    inner_h = h - 2 * pad_y
    n = len(history)

    def x_of(i):
        if n == 1:
            return w / 2
        return pad_x + (i / (n - 1)) * inner_w

    def y_of(v):
        # Clamp to 0–100
        v = max(0, min(100, v))
        return h - pad_y - (v / 100) * inner_h

    # 75% threshold dashed line
    threshold_y = y_of(75)
    threshold_line = (
        f'<line x1="{pad_x}" y1="{threshold_y:.1f}" '
        f'x2="{w - pad_x}" y2="{threshold_y:.1f}" '
        f'stroke="#2a2a2a" stroke-width="1" stroke-dasharray="4,4"/>'
    )

    if n == 1:
        cx, cy = x_of(0), y_of(history[0])
        svg_body = (
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="#b5ff4d"/>'
        )
    else:
        pts = [(x_of(i), y_of(v)) for i, v in enumerate(history)]
        line_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)

        # Filled area: line points + bottom-right + bottom-left
        area_pts = pts + [(pts[-1][0], h - pad_y), (pts[0][0], h - pad_y)]
        area_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in area_pts)

        dots = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.5" fill="#b5ff4d"/>'
            for x, y in pts
        )

        svg_body = (
            f'<polygon points="{area_str}" fill="url(#confGrad)"/>'
            f'<polyline points="{line_str}" fill="none" '
            f'stroke="#b5ff4d" stroke-width="2" stroke-linejoin="round"/>'
            f'{dots}'
        )

    svg = (
        f'<div class="confidence-graph">'
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" '
        f'width="100%" height="{h}" style="display:block;">'
        f'<defs>'
        f'<linearGradient id="confGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#b5ff4d" stop-opacity="0.35"/>'
        f'<stop offset="100%" stop-color="#b5ff4d" stop-opacity="0.03"/>'
        f'</linearGradient>'
        f'</defs>'
        f'{threshold_line}'
        f'{svg_body}'
        f'</svg>'
        f'</div>'
    )
    return svg
