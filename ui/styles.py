STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0d0d;
    color: #f0ede8;
}
.stApp { background-color: #0d0d0d; }
h1, h2, h3 { font-family: 'Syne', sans-serif; }

.main-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    color: #f0ede8;
    line-height: 1;
}
.subtitle {
    font-size: 0.9rem;
    color: #555;
    font-weight: 300;
    margin-top: 0.3rem;
    font-style: italic;
}
.phase-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #b5ff4d;
    margin-bottom: 0.4rem;
}
.stat-box {
    background: #141414;
    border: 1px solid #222;
    border-radius: 8px;
    padding: 1rem 0.5rem;
    text-align: center;
}
.stat-number {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    color: #f0ede8;
}
.stat-label {
    font-size: 0.65rem;
    color: #555;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-top: 0.2rem;
}
.info-text {
    font-size: 0.82rem;
    color: #555;
    text-align: center;
    margin-top: 0.5rem;
}
.filename-text {
    text-align: center;
    color: #444;
    font-size: 0.72rem;
    margin-top: 0.3rem;
    font-family: 'DM Sans', monospace;
}
.prob-label-keep {
    color: #b5ff4d;
    font-size: 0.78rem;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
}
.prob-label-delete {
    color: #ff4d4d;
    font-size: 0.78rem;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    text-align: right;
}

/* ── Button styling ── */
/* Wrap buttons in divs with specific classes to color them independently */
.keep-btn button {
    background-color: #0d2a12 !important;
    color: #b5ff4d !important;
    border: 1px solid #b5ff4d !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    font-size: 1rem !important;
    border-radius: 6px !important;
    width: 100% !important;
    padding: 0.9rem !important;
    transition: opacity 0.15s !important;
}
.keep-btn button:hover { opacity: 0.8 !important; }

.delete-btn button {
    background-color: #2a0d0d !important;
    color: #ff4d4d !important;
    border: 1px solid #ff4d4d !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    font-size: 1rem !important;
    border-radius: 6px !important;
    width: 100% !important;
    padding: 0.9rem !important;
    transition: opacity 0.15s !important;
}
.delete-btn button:hover { opacity: 0.8 !important; }

/* ── Per-tile buttons (compact, above each grid tile) ── */
.tile-keep-btn button {
    background-color: transparent !important;
    color: #b5ff4d !important;
    border: 1px solid #333 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.72rem !important;
    border-radius: 4px !important;
    padding: 0.28rem 0.2rem !important;
    transition: all 0.15s !important;
    width: 100% !important;
}
.tile-keep-btn button:hover {
    border-color: #b5ff4d !important;
    background-color: #0d2a12 !important;
}
.tile-del-btn button {
    background-color: transparent !important;
    color: #ff4d4d !important;
    border: 1px solid #333 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.72rem !important;
    border-radius: 4px !important;
    padding: 0.28rem 0.2rem !important;
    transition: all 0.15s !important;
    width: 100% !important;
}
.tile-del-btn button:hover {
    border-color: #ff4d4d !important;
    background-color: #2a0d0d !important;
}

/* ── Three-state banner ── */
.state-banner {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 0.75rem;
    border-radius: 20px;
    font-family: 'Syne', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.state-banner.cold {
    background: rgba(255, 77, 77, 0.08);
    border: 1px solid rgba(255, 77, 77, 0.25);
    color: #ff6b6b;
}
.state-banner.learning {
    background: rgba(255, 200, 50, 0.08);
    border: 1px solid rgba(255, 200, 50, 0.25);
    color: #ffc832;
}
.state-banner.ready {
    background: rgba(181, 255, 77, 0.08);
    border: 1px solid rgba(181, 255, 77, 0.25);
    color: #b5ff4d;
}
.toughest-text {
    font-size: 0.72rem;
    color: #666;
    font-family: 'DM Sans', sans-serif;
    margin-left: 0.6rem;
}

/* ── Confidence graph ── */
.confidence-graph {
    background: #111;
    border: 1px solid #1e1e1e;
    border-radius: 8px;
    padding: 0.4rem 0.5rem;
    margin: 0.5rem 0 0.2rem 0;
}

/* Progress bar color */
.stProgress > div > div > div > div { background-color: #b5ff4d !important; }

/* Text input */
.stTextInput input {
    background: #141414 !important;
    border: 1px solid #2a2a2a !important;
    color: #f0ede8 !important;
    font-family: 'DM Sans', sans-serif !important;
    border-radius: 6px !important;
}

/* Horizontal rule */
hr { border: none; border-top: 1px solid #1a1a1a; margin: 1.2rem 0; }
</style>
"""
