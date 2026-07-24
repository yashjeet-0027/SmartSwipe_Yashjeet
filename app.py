import streamlit as st
from ui.styles import STYLES
from state import init_state
from ui.screens.setup import render_setup
from ui.screens.swipe import render_swipe
from ui.screens.done import render_done

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartSwipe",
    page_icon="✦",
    layout="centered"
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STYLING
# Dark editorial aesthetic. Syne for headings, DM Sans for body.
# Acid green (#b5ff4d) for Keep, warm red (#ff4d4d) for Delete.
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(STYLES, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PERSISTENT HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">SmartSwipe ✦</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-powered gallery cleanup · MobileNetV2 + Active Learning</div>',
    unsafe_allow_html=True
)
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────────────────────────────────────
init_state()

# ─────────────────────────────────────────────────────────────────────────────
# PHASE ROUTER
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.phase == "setup":
    render_setup()
elif st.session_state.phase == "swiping":
    render_swipe()
elif st.session_state.phase == "done":
    render_done()
