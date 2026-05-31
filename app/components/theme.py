"""
acoustiq/app/components/theme.py

Capgemini brand styling for the Streamlit app.

Palette:
    Midnight     #12005A   primary navy-purple
    Cyan         #12ABDB   accent / links / focus
    Teal light   #00B5A4   stat panels (gradient top)
    Teal dark    #006B5F   stat panels (gradient bottom)
    Cream        #FAFAFC   page background
    Charcoal     #1A1A2E   primary text
"""

import streamlit as st


CAPGEMINI_CSS = """
<style>
/* ===== Brand variables ===== */
:root {
    --cap-midnight: #12005A;
    --cap-cyan: #12ABDB;
    --cap-teal-light: #00B5A4;
    --cap-teal-dark: #006B5F;
    --cap-cream: #FAFAFC;
    --cap-charcoal: #1A1A2E;
    --cap-slate: #6B6B7E;
    --cap-mist: #E5E5EC;
}

/* ===== Global typography ===== */
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: var(--cap-charcoal);
}

/* ===== Headings ===== */
h1, h2, h3, h4 {
    color: var(--cap-midnight);
    font-weight: 600;
    letter-spacing: -0.01em;
}

h1 {
    font-size: 2.2rem !important;
    font-weight: 500 !important;
    margin-bottom: 0.3rem !important;
}

/* ===== Sidebar styling ===== */
section[data-testid="stSidebar"] {
    background-color: var(--cap-midnight);
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .stRadio > label {
    color: var(--cap-cyan) !important;
    font-weight: 600;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

section[data-testid="stSidebar"] [data-baseweb="radio"] label {
    color: #FFFFFF !important;
    padding: 0.35rem 0;
}

/* ===== Buttons ===== */
.stButton > button {
    background-color: var(--cap-midnight);
    color: #FFFFFF;
    border: none;
    border-radius: 4px;
    padding: 0.5rem 1.2rem;
    font-weight: 500;
    transition: all 0.2s;
}

.stButton > button:hover {
    background-color: var(--cap-cyan);
    color: #FFFFFF;
    border: none;
}

/* ===== Metric cards ===== */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #FFFFFF 0%, #F8F9FB 100%);
    border-left: 4px solid var(--cap-cyan);
    padding: 1rem 1.2rem;
    border-radius: 4px;
    box-shadow: 0 1px 3px rgba(18, 0, 90, 0.06);
}

[data-testid="stMetricValue"] {
    color: var(--cap-midnight) !important;
    font-size: 1.8rem;
    font-weight: 600;
}

[data-testid="stMetricLabel"] {
    color: var(--cap-slate) !important;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

/* ===== Alerts / info / warning / success / error ===== */
.stAlert {
    border-radius: 4px;
    border-left-width: 4px;
}

/* ===== Tabs ===== */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid var(--cap-mist);
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent;
    color: var(--cap-slate);
    border-radius: 4px 4px 0 0;
    padding: 0.5rem 1.2rem;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background-color: var(--cap-midnight);
    color: #FFFFFF !important;
}

/* ===== Custom badge styles ===== */
.cap-badge {
    display: inline-block;
    background: linear-gradient(135deg, var(--cap-teal-light) 0%, var(--cap-teal-dark) 100%);
    color: #FFFFFF;
    padding: 0.25rem 0.7rem;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}

.cap-badge-cyan {
    background: var(--cap-cyan);
}

.cap-badge-amber {
    background: #F59E0B;
}

/* "Powered by Claude" badge */
.claude-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: linear-gradient(135deg, #D97706 0%, #B45309 100%);
    color: #FFFFFF;
    padding: 0.3rem 0.8rem;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

/* ===== Hero stat panel ===== */
.cap-hero {
    background: linear-gradient(135deg, var(--cap-teal-light) 0%, var(--cap-teal-dark) 100%);
    color: #FFFFFF;
    padding: 2rem;
    border-radius: 6px;
    margin: 1rem 0;
}

.cap-hero-eyebrow {
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    opacity: 0.85;
    margin-bottom: 0.5rem;
}

.cap-hero-number {
    font-size: 3.5rem;
    font-weight: 300;
    line-height: 1;
    margin-bottom: 0.5rem;
}

.cap-hero-label {
    font-size: 1rem;
    font-weight: 400;
    line-height: 1.5;
    opacity: 0.95;
}

/* ===== "Make it real" tagline ===== */
.cap-tagline {
    font-size: 0.9rem;
    color: #FFFFFF;
    margin-top: 1rem;
    font-style: italic;
}

.cap-tagline-accent {
    color: var(--cap-cyan);
    font-weight: 600;
}

/* ===== Cascade step cards ===== */
.cascade-step {
    background: #FFFFFF;
    border: 1px solid var(--cap-mist);
    border-left: 4px solid var(--cap-cyan);
    padding: 1rem 1.2rem;
    margin: 0.6rem 0;
    border-radius: 4px;
    box-shadow: 0 1px 3px rgba(18, 0, 90, 0.04);
}

.cascade-step-active {
    border-left-color: var(--cap-teal-light);
    background: linear-gradient(135deg, #FFFFFF 0%, #F0FBFA 100%);
}

.cascade-step-header {
    color: var(--cap-midnight);
    font-weight: 600;
    font-size: 1rem;
    margin-bottom: 0.3rem;
}

.cascade-step-time {
    color: var(--cap-slate);
    font-size: 0.75rem;
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
}

.cascade-step-detail {
    color: var(--cap-charcoal);
    font-size: 0.9rem;
    line-height: 1.45;
    margin-top: 0.4rem;
}

/* ===== Divider styling ===== */
hr {
    border-color: var(--cap-mist);
    margin: 1.5rem 0;
}

/* ===== Selectbox + input focus ===== */
.stSelectbox > div > div {
    border-color: var(--cap-mist);
}

.stSelectbox > div > div:focus-within {
    border-color: var(--cap-cyan);
}

/* ===== Hide Streamlit chrome ===== */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* ===== File uploader ===== */
[data-testid="stFileUploader"] {
    background: #F8F9FB;
    border: 2px dashed var(--cap-mist);
    border-radius: 6px;
    padding: 0.5rem;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--cap-cyan);
}

/* ===== Subtle dataframe styling ===== */
.stDataFrame {
    border: 1px solid var(--cap-mist);
    border-radius: 4px;
}
</style>
"""


def apply_capgemini_theme():
    """Inject Capgemini brand CSS into the Streamlit app."""
    st.markdown(CAPGEMINI_CSS, unsafe_allow_html=True)


def hero_stat(eyebrow: str, number: str, label: str):
    """Render a hero stat panel matching the Capgemini deck aesthetic."""
    st.markdown(
        f"""
        <div class="cap-hero">
            <div class="cap-hero-eyebrow">{eyebrow}</div>
            <div class="cap-hero-number">{number}</div>
            <div class="cap-hero-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def claude_badge():
    """Render the 'Powered by Anthropic Claude' badge."""
    st.markdown(
        """
        <div class="claude-badge">
            ✦ Powered by Anthropic Claude
        </div>
        """,
        unsafe_allow_html=True,
    )


def cap_badge(text: str, variant: str = "teal"):
    """Render a generic Capgemini-style badge.

    variant: 'teal' (default), 'cyan', 'amber'
    """
    cls = "cap-badge"
    if variant == "cyan":
        cls += " cap-badge-cyan"
    elif variant == "amber":
        cls += " cap-badge-amber"
    return f'<span class="{cls}">{text}</span>'


def cascade_step(time: str, title: str, detail: str, active: bool = False):
    """Render a single step in the Response Cascade journey."""
    cls = "cascade-step cascade-step-active" if active else "cascade-step"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="cascade-step-time">{time}</div>
            <div class="cascade-step-header">{title}</div>
            <div class="cascade-step-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
