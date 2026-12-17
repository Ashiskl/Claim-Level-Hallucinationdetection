"""
Claim-Level Hallucination Detection — Interactive Web App (Enhanced Frontend)
=============================================================================

Retrieval-Augmented Verification Framework for Educational Language Models.
Local, API-free transformer models (DeBERTa-MNLI + sentence-transformers).

Run:  streamlit run app.py
"""

from __future__ import annotations

import io
import html as ihtml
import json
import csv
from pathlib import Path
from typing import List, Dict

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Local imports
from claim_detector import (
    HallucinationDetector,
    VerificationResult,
    Claim,
    VERDICT_LABELS,
    _TRANSFORMERS_AVAILABLE,
    SHAPResult,
    LIMEResult,
    compare_shap_lime,
    _SHAP_AVAILABLE,
    _SHAP_VERSION,
    _LIME_AVAILABLE,
    _LIME_VERSION,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "data" / "knowledge_base"
CLAIMS_CSV = BASE_DIR / "data" / "educational_claims.csv"
TEST_CASES_JSON = BASE_DIR / "tests" / "test_cases.json"

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DOMAINS = [
    "STEM",
    "History",
    "Medicine",
    "Programming",
    "DBMS",
    "Java",
    "Operating Systems",
    "Data Structures & Algorithms",
]

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Claim-Level Hallucination Detection (RAG)",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": "https://github.com",
        "Report a bug": "https://github.com",
        "About": "Claim-Level Hallucination Detection in Educational Language Models: A Retrieval-Augmented Verification Framework",
    },
)

# ---------------------------------------------------------------------------
# Enhanced CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        --primary: #1f3a5f;
        --secondary: #2e6da4;
        --accent: #e8f4fd;
        --success: #1e7a3d;
        --danger: #c0392b;
        --warning: #b7950b;
        --muted: #6b7a89;
        --light: #f4f6f8;
        --border: #dfe3e6;
    }

    .main-header {
        font-size: 2.6rem;
        font-weight: 800;
        color: var(--primary);
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.5px;
    }
    .sub-header {
        font-size: 1.15rem;
        color: var(--muted);
        margin-bottom: 1.5rem;
        font-weight: 400;
    }
    .verdict-supported {
        background: #e7f7ec;
        color: var(--success);
        padding: 0.45rem 0.9rem;
        border-radius: 8px;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #b7e4c7;
        box-shadow: 0 1px 2px rgba(30,122,61,0.1);
    }
    .verdict-contradicted {
        background: #fdecea;
        color: var(--danger);
        padding: 0.45rem 0.9rem;
        border-radius: 8px;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #f5b7b1;
        box-shadow: 0 1px 2px rgba(192,57,43,0.1);
    }
    .verdict-noevidence {
        background: #fdf6e3;
        color: var(--warning);
        padding: 0.45rem 0.9rem;
        border-radius: 8px;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #f9e79f;
        box-shadow: 0 1px 2px rgba(183,149,11,0.1);
    }
    .metric-card {
        background: #ffffff;
        padding: 1.1rem 1rem;
        border-radius: 10px;
        border: 1px solid var(--border);
        text-align: center;
        box-shadow: 0 2px 6px rgba(31,58,95,0.06);
        height: 100%;
    }
    .metric-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: var(--primary);
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.8rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 0.25rem;
    }
    .claim-card {
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1rem 1.1rem;
        margin: 0.5rem 0;
        background: #ffffff;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .claim-card:hover {
        box-shadow: 0 4px 12px rgba(31,58,95,0.08);
        border-color: var(--secondary);
    }
    .claim-text {
        font-size: 1.02rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 0.55rem;
        line-height: 1.5;
    }
    .method-chip {
        background: #eef1f5;
        padding: 0.12rem 0.55rem;
        border-radius: 6px;
        font-size: 0.72rem;
        color: #4a5568;
        font-weight: 600;
        border: 1px solid #dfe3e6;
    }
    .footer {
        margin-top: 2.5rem;
        padding-top: 1.2rem;
        border-top: 1px solid var(--border);
        color: var(--muted);
        font-size: 0.82rem;
        line-height: 1.5;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"] {
        background: var(--primary);
        border: none;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--secondary);
        transform: translateY(-1px);
    }
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.6rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .status-ok { background: #e7f7ec; color: #1e7a3d; border: 1px solid #b7e4c7; }
    .status-err { background: #fdecea; color: #c0392b; border: 1px solid #f5b7b1; }
    .status-wait { background: #fdf6e3; color: #b7950b; border: 1px solid #f9e79f; }
    .status-init { background: #eef1f5; color: #4a5568; border: 1px solid #dfe3e6; }
    .domain-pill {
        display: inline-block;
        background: var(--accent);
        color: var(--primary);
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.3rem;
        border: 1px solid #bcd9ec;
    }
    .empty-state {
        text-align: center;
        padding: 3rem 1rem;
        color: var(--muted);
    }
    .empty-state h3 { color: var(--primary); margin-bottom: 0.5rem; }
    .evidence-box {
        background: #fdfdfd;
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
        color: #34495e;
    }
    .evidence-source {
        font-size: 0.78rem;
        color: var(--muted);
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "detector" not in st.session_state:
    st.session_state.detector = None
if "detector_mode" not in st.session_state:
    st.session_state.detector_mode = "hybrid"
if "detector_nli_model" not in st.session_state:
    st.session_state.detector_nli_model = DEFAULT_NLI_MODEL
if "detector_embed_model" not in st.session_state:
    st.session_state.detector_embed_model = DEFAULT_EMBED_MODEL
if "detector_ready" not in st.session_state:
    st.session_state.detector_ready = False
if "model_status" not in st.session_state:
    st.session_state.model_status = {}
if "history" not in st.session_state:
    st.session_state.history: List[Dict] = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "shap_cache" not in st.session_state:
    st.session_state.shap_cache: Dict[str, SHAPResult] = {}
if "lime_cache" not in st.session_state:
    st.session_state.lime_cache: Dict[str, LIMEResult] = {}
if "xai_claim" not in st.session_state:
    st.session_state.xai_claim = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    st.sidebar.title("🎛️ Control Panel")
    st.sidebar.markdown("---")

    st.sidebar.subheader("📚 Subject Domain")
    domain = st.sidebar.selectbox(
        "Select domain",
        DOMAINS,
        index=0,
        help="Chooses the curriculum knowledge base for verification.",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("🧠 Detection Mode")
    mode = st.sidebar.selectbox(
        "Mode",
        [
            "Rule-based (instant)",
            "Transformer (DeBERTa-MNLI)",
            "Hybrid (recommended)",
        ],
        index=2,
        help="Rule-based: no downloads. Transformer: local DeBERTa-MNLI + embeddings. Hybrid: transformer with rule fallback.",
    )
    mode_key = {
        "Rule-based (instant)": "rule",
        "Transformer (DeBERTa-MNLI)": "transformer",
        "Hybrid (recommended)": "hybrid",
    }[mode]

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Model Settings")
    nli_model = st.sidebar.text_input(
        "NLI model (HuggingFace)",
        value=DEFAULT_NLI_MODEL,
        help="Local DeBERTa-MNLI for claim verification.",
    )
    embed_model = st.sidebar.text_input(
        "Embedding model",
        value=DEFAULT_EMBED_MODEL,
        help="sentence-transformers for semantic retrieval.",
    )
    conf_thresh = st.sidebar.slider(
        "Min. confidence to display",
        0.0, 1.0, 0.0, 0.05,
    )

    load_btn = st.sidebar.button("Load / Reload Models", width="stretch")

    st.sidebar.markdown("---")
    st.sidebar.subheader("📄 Knowledge Base")
    kb_files = sorted([p.name for p in KB_DIR.glob("*.txt")])
    kb_file = st.sidebar.selectbox("Curriculum document", kb_files, index=0)
    with st.sidebar.expander("Preview document", expanded=False):
        try:
            kb_text = (KB_DIR / kb_file).read_text(encoding="utf-8")
            st.text_area(
                "Preview",
                value=kb_text[:1200] + ("..." if len(kb_text) > 1200 else ""),
                height=160,
                disabled=True,
                label_visibility="collapsed",
            )
        except Exception as e:
            st.error(str(e))

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<div class='footer'>Claim-Level Hallucination Detection<br>"
        "Educational AI Safety • Local models, no API key</div>",
        unsafe_allow_html=True,
    )

    return domain, mode_key, nli_model, embed_model, conf_thresh, load_btn, kb_file


# ---------------------------------------------------------------------------
# Detector lifecycle
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_cached_detector(mode_key: str, nli_model: str, embed_model: str) -> HallucinationDetector:
    """Shared process-wide detector cache so cloud visitors reuse one model in RAM."""
    det = HallucinationDetector(
        KB_DIR,
        mode=mode_key,
        nli_model_name=nli_model,
        embed_model_name=embed_model,
    )
    if mode_key != "rule":
        det._ensure_transformers()
    else:
        det.kb.load()
    return det


def get_detector(mode_key: str, nli_model: str, embed_model: str, force_reload: bool = False) -> HallucinationDetector:
    if force_reload:
        _load_cached_detector.clear()

    need_recreate = (
        force_reload
        or st.session_state.detector is None
        or st.session_state.detector_mode != mode_key
        or st.session_state.detector_nli_model != nli_model
        or st.session_state.detector_embed_model != embed_model
    )
    if need_recreate:
        det = _load_cached_detector(mode_key, nli_model, embed_model)
        st.session_state.detector = det
        st.session_state.detector_mode = mode_key
        st.session_state.detector_nli_model = nli_model
        st.session_state.detector_embed_model = embed_model
        st.session_state.detector_ready = (
            mode_key == "rule"
            or (
                (det.embed_retriever is not None and det.embed_retriever._ready)
                and (det.nli_verifier is not None and det.nli_verifier._ready)
            )
        )
        st.session_state.model_status = {
            "transformers_available": _TRANSFORMERS_AVAILABLE,
            "embed_ready": det.embed_retriever is not None and det.embed_retriever._ready,
            "embed_error": det.embed_retriever._error if det.embed_retriever else "not initialized",
            "nli_ready": det.nli_verifier is not None and det.nli_verifier._ready,
            "nli_error": det.nli_verifier._error if det.nli_verifier else "not initialized",
            "mode": mode_key,
        }
    return st.session_state.detector


# ---------------------------------------------------------------------------
# Helper UI: Charts & Explainability
# ---------------------------------------------------------------------------

def verdict_badge(verdict: str) -> str:
    v = verdict.lower()
    cls = {
        "supported": "verdict-supported",
        "contradicted": "verdict-contradicted",
    }.get(v, "verdict-noevidence")
    return f'<span class="{cls}">{verdict}</span>'


def factuality_gauge(score: float) -> go.Figure:
    pct = score * 100
    color = "#1e7a3d" if score >= 0.7 else ("#b7950b" if score >= 0.4 else "#c0392b")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            domain={"x": [0, 1], "y": [0, 1]},
            number={"suffix": "%", "font": {"size": 34, "color": "#1f3a5f"}},
            gauge={
                "axis": {"range": [None, 100], "tickwidth": 1, "tickcolor": "#dfe3e6"},
                "bar": {"color": color, "thickness": 0.45},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#eef1f5",
                "steps": [
                    {"range": [0, 40], "color": "#fdecea"},
                    {"range": [40, 70], "color": "#fdf6e3"},
                    {"range": [70, 100], "color": "#e7f7ec"},
                ],
                "threshold": {
                    "line": {"color": "#1f3a5f", "width": 3},
                    "value": pct,
                },
            },
        )
    )
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=30, b=20),
        font=dict(family="Inter, system-ui, sans-serif"),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def verdict_distribution_chart(supported: int, contradicted: int, no_evidence: int) -> go.Figure:
    labels = ["Supported", "Contradicted", "No Evidence"]
    values = [supported, contradicted, no_evidence]
    colors = ["#1e7a3d", "#c0392b", "#b7950b"]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
                hole=0.55,
                textinfo="label+percent",
                hoverinfo="label+value",
                textfont=dict(size=13, color="white"),
            )
        ]
    )
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        paper_bgcolor="white",
        annotations=[dict(text="Claims", x=0.5, y=0.5, font_size=14, showarrow=False)],
    )
    return fig


def explainability_chart(features: Dict[str, float]) -> go.Figure:
    """
    SHAP-style lightweight feature attribution bar chart.
    Positive values push toward 'Contradicted', negative toward 'Supported'.
    """
    if not features:
        fig = go.Figure()
        fig.update_layout(
            height=250,
            margin=dict(l=20, r=20, t=30, b=20),
            annotations=[dict(text="No explainability features available", x=0.5, y=0.5, showarrow=False)],
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        return fig

    # Sort by absolute value for display
    items = sorted(features.items(), key=lambda x: abs(x[1]), reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#c0392b" if v > 0 else "#1e7a3d" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(color="white", width=1)),
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            textfont=dict(size=11),
        )
    )
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=40, b=40),
        title=dict(text="Feature Attribution (Why this verdict?)", x=0.5, xanchor="center", font=dict(size=13, color="#1f3a5f")),
        xaxis=dict(title="Impact on Contradiction", range=[-1, 1], tickformat=".2f"),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=11),
    )
    return fig


def shap_token_chart(shap_res: SHAPResult, target_class: str) -> go.Figure:
    """Plotly horizontal bar chart of genuine token-level Shapley values."""
    items = shap_res.top_tokens(target_class, top_k=12)
    base_val = shap_res.base_values.get(target_class, 0.0)
    pred_val = shap_res.predicted_probs.get(target_class, 0.0)
    if not items:
        fig = go.Figure()
        fig.update_layout(
            height=240,
            annotations=[dict(text="No SHAP token attributions available", x=0.5, y=0.5, showarrow=False)],
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        return fig

    names = [tok for tok, _ in items]
    vals = [val for _, val in items]
    colors = ["#dc3545" if v >= 0 else "#1e88e5" for v in vals]
    max_abs = max((abs(v) for v in vals), default=0.1)
    pad = max(0.05, max_abs * 1.25)

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(color="white", width=1)),
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
            textfont=dict(size=11),
        )
    )
    fig.update_layout(
        height=max(260, 28 * len(names) + 90),
        margin=dict(l=10, r=20, t=55, b=40),
        title=dict(
            text=f"SHAP Token Contributions → {target_class}<br>"
                 f"<sup style='color:#6b7a89'>Base E[f(x)] = {base_val:.3f} → Output f(x) = {pred_val:.3f}</sup>",
            x=0.5,
            xanchor="center",
            font=dict(size=13, color="#1f3a5f"),
        ),
        xaxis=dict(title="Shapley Value (φᵢ)", range=[-pad, pad], zeroline=True, zerolinecolor="#95a5a6"),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=11),
    )
    return fig


def lime_token_chart(lime_res: LIMEResult, target_class: str) -> go.Figure:
    """Plotly horizontal bar chart of genuine LIME local surrogate word weights."""
    items = lime_res.top_words(target_class, top_k=12)
    intercept = lime_res.intercept_by_class.get(target_class, 0.0)
    pred_val = lime_res.predicted_probs.get(target_class, 0.0)
    if not items:
        fig = go.Figure()
        fig.update_layout(
            height=240,
            annotations=[dict(text="No LIME word weights available", x=0.5, y=0.5, showarrow=False)],
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        return fig

    names = [w for w, _ in items]
    vals = [val for _, val in items]
    colors = ["#1e7a3d" if v >= 0 else "#e67e22" for v in vals]
    max_abs = max((abs(v) for v in vals), default=0.1)
    pad = max(0.05, max_abs * 1.25)

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(color="white", width=1)),
            text=[f"{v:+.4f}" for v in vals],
            textposition="outside",
            textfont=dict(size=11),
        )
    )
    fig.update_layout(
        height=max(260, 28 * len(names) + 90),
        margin=dict(l=10, r=20, t=55, b=40),
        title=dict(
            text=f"LIME Local Surrogate Weights → {target_class}<br>"
                 f"<sup style='color:#6b7a89'>Intercept = {intercept:.3f} · Model P = {pred_val:.3f} · Local R² = {lime_res.r2_score:.3f}</sup>",
            x=0.5,
            xanchor="center",
            font=dict(size=13, color="#1f3a5f"),
        ),
        xaxis=dict(title="LIME Local Weight", range=[-pad, pad], zeroline=True, zerolinecolor="#95a5a6"),
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=11),
    )
    return fig


def shap_vs_lime_chart(comp: Dict) -> go.Figure:
    """Grouped horizontal bar chart comparing SHAP and LIME attributions side-by-side."""
    rows = comp.get("rows", [])
    if not rows:
        fig = go.Figure()
        fig.update_layout(height=240, paper_bgcolor="white", plot_bgcolor="white")
        return fig

    words = [r["word"] for r in rows]
    shap_vals = [r["shap"] for r in rows]
    lime_vals = [r["lime"] for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="SHAP (Shapley φ)",
            y=words,
            x=shap_vals,
            orientation="h",
            marker_color="#dc3545",
            text=[f"{v:+.3f}" for v in shap_vals],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="LIME (Local Weight)",
            y=words,
            x=lime_vals,
            orientation="h",
            marker_color="#1e7a3d",
            text=[f"{v:+.3f}" for v in lime_vals],
            textposition="auto",
        )
    )
    fig.update_layout(
        barmode="group",
        height=max(290, 34 * len(words) + 90),
        margin=dict(l=10, r=20, t=50, b=40),
        title=dict(
            text=f"SHAP vs. LIME Word Attribution Comparison ({comp.get('target_class', '')})",
            x=0.5,
            xanchor="center",
            font=dict(size=13, color="#1f3a5f"),
        ),
        xaxis=dict(title="Attribution Weight", zeroline=True, zerolinecolor="#95a5a6"),
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=11),
    )
    return fig


def render_xai_panel(
    detector: HallucinationDetector,
    claim: Claim,
    key_prefix: str,
    shap_max_evals: int = 64,
    lime_num_samples: int = 80,
    lime_num_features: int = 10,
) -> None:
    """Reusable interactive SHAP & LIME panel for any verified Claim."""
    if not claim.evidence:
        st.info("No retrieved evidence for this claim — SHAP & LIME require a retrieved evidence passage.")
        return

    cache_id = f"{claim.claim_id}|{claim.method}|{hash(claim.text)}|{hash(claim.evidence)}"
    shap_key = f"{cache_id}|{shap_max_evals}"
    lime_key = f"{cache_id}|{lime_num_samples}|{lime_num_features}"

    b1, b2, b3 = st.columns(3)
    with b1:
        run_shap = st.button(
            "🔴 Run SHAP",
            key=f"{key_prefix}_btn_shap",
            width="stretch",
            disabled=not _SHAP_AVAILABLE,
        )
    with b2:
        run_lime = st.button(
            "🟢 Run LIME",
            key=f"{key_prefix}_btn_lime",
            width="stretch",
            disabled=not _LIME_AVAILABLE,
        )
    with b3:
        run_both = st.button(
            "⚡ Run SHAP + LIME",
            type="primary",
            key=f"{key_prefix}_btn_both",
            width="stretch",
            disabled=not (_SHAP_AVAILABLE or _LIME_AVAILABLE),
        )

    if run_shap or run_both:
        if _SHAP_AVAILABLE:
            with st.spinner("Computing SHAP token Shapley values..."):
                st.session_state.shap_cache[shap_key] = detector.explain_claim_shap(
                    claim, max_evals=shap_max_evals
                )
    if run_lime or run_both:
        if _LIME_AVAILABLE:
            with st.spinner("Computing LIME local linear surrogate..."):
                st.session_state.lime_cache[lime_key] = detector.explain_claim_lime(
                    claim, num_samples=lime_num_samples, num_features=lime_num_features
                )

    shap_res: SHAPResult | None = st.session_state.shap_cache.get(shap_key)
    lime_res: LIMEResult | None = st.session_state.lime_cache.get(lime_key)

    if not shap_res and not lime_res:
        st.caption("Click **Run SHAP**, **Run LIME**, or **Run SHAP + LIME** to compute token-level explanations for this claim.")
        return

    default_idx = VERDICT_LABELS.index(claim.verdict) if claim.verdict in VERDICT_LABELS else 0
    target_class = st.selectbox(
        "Explain probability for class:",
        VERDICT_LABELS,
        index=default_idx,
        key=f"{key_prefix}_xai_target_cls",
    )

    if shap_res and lime_res:
        col_s, col_l = st.columns(2)
    else:
        col_s = st.container()
        col_l = st.container()

    if shap_res:
        with col_s:
            st.markdown("#### 🔴 SHAP Explanation (Shapley Values)")
            if shap_res.error:
                st.error(shap_res.error)
            else:
                base_v = shap_res.base_values.get(target_class, 0.0)
                pred_v = shap_res.predicted_probs.get(target_class, 0.0)
                delta = pred_v - base_v
                sm1, sm2, sm3 = st.columns(3)
                sm1.metric("Base E[f(x)]", f"{base_v:.3f}")
                sm2.metric(f"P({target_class})", f"{pred_v:.3f}", f"{delta:+.3f}")
                sm3.metric("Engine", shap_res.method.title())
                st.caption("🔴 Red = increases class probability (+) · 🔵 Blue = decreases class probability (−) · Hover tokens for exact φᵢ")
                st.markdown(
                    f"<div class='evidence-box'>{shap_res.highlighted_html(target_class)}</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    shap_token_chart(shap_res, target_class),
                    width="stretch",
                    key=f"{key_prefix}_shap_chart_{target_class}",
                )

    if lime_res:
        with col_l:
            st.markdown("#### 🟢 LIME Explanation (Local Linear Surrogate)")
            if lime_res.error:
                st.error(lime_res.error)
            else:
                inter_v = lime_res.intercept_by_class.get(target_class, 0.0)
                pred_v = lime_res.predicted_probs.get(target_class, 0.0)
                lm1, lm2, lm3 = st.columns(3)
                lm1.metric("Local Fidelity R²", f"{lime_res.r2_score:.3f}")
                lm2.metric("Intercept", f"{inter_v:.3f}")
                lm3.metric(f"P({target_class})", f"{pred_v:.3f}")
                st.caption("🟢 Green = supports class (+) · 🟠 Orange = opposes class (−) · Hover tokens for exact weight")
                st.markdown(
                    f"<div class='evidence-box'>{lime_res.highlighted_html(target_class)}</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    lime_token_chart(lime_res, target_class),
                    width="stretch",
                    key=f"{key_prefix}_lime_chart_{target_class}",
                )

    if shap_res and not shap_res.error and lime_res and not lime_res.error:
        st.markdown("---")
        st.markdown("#### ⚖️ SHAP vs. LIME Agreement")
        comp = compare_shap_lime(shap_res, lime_res, target_class=target_class)
        a1, a2, a3 = st.columns(3)
        a1.metric("Sign Agreement", f"{comp['sign_agreement']:.0%}")
        a2.metric(
            "Pearson Correlation",
            f"{comp['pearson_correlation']:.3f}" if comp["pearson_correlation"] is not None else "N/A",
        )
        a3.metric("Shared Ranked Words", comp["shared_words"])
        st.plotly_chart(
            shap_vs_lime_chart(comp),
            width="stretch",
            key=f"{key_prefix}_compare_chart_{target_class}",
        )


def render_claim_card(claim: Claim, idx: int, detector: HallucinationDetector | None = None) -> None:
    badge = verdict_badge(claim.verdict)
    method_label = "🤖 Transformer" if claim.method == "transformer" else "📋 Rule-based"
    confidence_color = (
        "#1e7a3d" if claim.confidence >= 0.7 else ("#b7950b" if claim.confidence >= 0.4 else "#c0392b")
    )
    with st.container():
        st.markdown(
            f"""
            <div class="claim-card">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:0.4rem;">
                    <div class="claim-text">Claim #{idx}: {claim.text}</div>
                    <span style="font-size:0.78rem; font-weight:700; color:{confidence_color};">{claim.confidence:.0%}</span>
                </div>
                <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:0.5rem;">
                    {badge}
                    <span class="method-chip">{method_label}</span>
                    <span style="background:var(--light); padding:0.18rem 0.55rem; border-radius:6px; font-size:0.78rem; color:var(--muted); border:1px solid var(--border);">Domain: {claim.domain}</span>
                </div>
                <div style="margin-top:0.5rem; font-size:0.88rem; color:#4a5568;">
                    <b style="color:var(--muted);">Evidence:</b> {claim.evidence[:260]}{'…' if len(claim.evidence) > 260 else ''}
                </div>
                <div style="margin-top:0.35rem; font-size:0.82rem; color:#7f8c8d; font-style:italic;">
                    {claim.explanation}
                </div>
                {f'<div style="margin-top:0.3rem; font-size:0.78rem; color:#95a5a6;">Source: {claim.source_document}</div>' if claim.source_document else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---- Expander: RAG Retrieval Evidence ----
        with st.expander(f"📚 Retrieved Evidence (RAG) — Claim #{idx}", expanded=False):
            if claim.retrieved_candidates:
                st.markdown("**Top retrieved sentences from curriculum knowledge base:**")
                for i, (sent, dom, src, sc) in enumerate(claim.retrieved_candidates[:5], start=1):
                    st.markdown(
                        f"""
                        <div class="evidence-box">
                            <div class="evidence-source">#{i} · Source: <code>{ihtml.escape(str(src))}</code> · Domain: <code>{ihtml.escape(str(dom))}</code> · Similarity: {sc:.3f}</div>
                            {ihtml.escape(sent)}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No retrieval candidates (rule-based fallback or no match).")

        # ---- Expander: Explainability ----
        with st.expander(f"🔍 Explainability (SHAP, LIME & Features) — Claim #{idx}", expanded=False):
            if claim.explain_html:
                st.markdown(claim.explain_html, unsafe_allow_html=True)
            if claim.explain_features:
                st.plotly_chart(
                    explainability_chart(claim.explain_features),
                    width="stretch",
                    key=f"explain_resp_{idx}_{claim.claim_id}",
                )
            if detector is not None:
                st.markdown("##### Token-Level XAI (SHAP & LIME)")
                render_xai_panel(detector, claim, key_prefix=f"resp_card_{idx}_{claim.claim_id}")
            if not claim.explain_features and not claim.explain_html:
                st.info("Explainability not available for this prediction.")


def export_csv(result: VerificationResult) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([
        "claim_id", "claim_text", "domain", "verdict", "confidence", "method",
        "retrieval_score", "evidence", "source_document", "explanation",
    ])
    for c in result.claims:
        w.writerow([
            c.claim_id, c.text, c.domain, c.verdict, c.confidence, c.method,
            c.retrieval_score, c.evidence, c.source_document, c.explanation,
        ])
    return buf.getvalue().encode("utf-8")


def export_json(result: VerificationResult) -> bytes:
    payload = {
        "overall_factuality": result.overall_factuality,
        "hallucination_rate": result.hallucination_rate,
        "supported_count": result.supported_count,
        "contradicted_count": result.contradicted_count,
        "no_evidence_count": result.no_evidence_count,
        "total_claims": result.total_claims,
        "domain": result.domain,
        "mode": result.mode,
        "claims": [c.to_dict() for c in result.claims],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
def render_header():
    st.markdown('<div class="main-header">🎓 Claim-Level Hallucination Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">A Retrieval-Augmented Verification Framework for Educational Language Models. '
        'Local transformer models — no API key or credit card required.</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    domain, mode_key, nli_model, embed_model, conf_thresh, load_btn, kb_file = render_sidebar()

    DETECTOR = get_detector(mode_key, nli_model, embed_model, force_reload=load_btn)

    if load_btn:
        with st.spinner("Loading transformer models (first run may take a minute)..."):
            ok = DETECTOR._ensure_transformers()
        st.session_state.detector_ready = ok
        st.session_state.model_status = {
            "transformers_available": _TRANSFORMERS_AVAILABLE,
            "embed_ready": DETECTOR.embed_retriever is not None and DETECTOR.embed_retriever._ready,
            "embed_error": DETECTOR.embed_retriever._error if DETECTOR.embed_retriever else "not initialized",
            "nli_ready": DETECTOR.nli_verifier is not None and DETECTOR.nli_verifier._ready,
            "nli_error": DETECTOR.nli_verifier._error if DETECTOR.nli_verifier else "not initialized",
            "mode": mode_key,
        }
        if ok:
            st.sidebar.success("✅ Models loaded successfully!")
        else:
            st.sidebar.error("⚠️ Model loading failed — rule-based fallback active.")
    elif mode_key != "rule" and not st.session_state.detector_ready:
        with st.spinner("Loading transformer models..."):
            ok = DETECTOR._ensure_transformers()
        st.session_state.detector_ready = ok
        st.session_state.model_status = {
            "transformers_available": _TRANSFORMERS_AVAILABLE,
            "embed_ready": DETECTOR.embed_retriever is not None and DETECTOR.embed_retriever._ready,
            "embed_error": DETECTOR.embed_retriever._error if DETECTOR.embed_retriever else "not initialized",
            "nli_ready": DETECTOR.nli_verifier is not None and DETECTOR.nli_verifier._ready,
            "nli_error": DETECTOR.nli_verifier._error if DETECTOR.nli_verifier else "not initialized",
            "mode": mode_key,
        }

    render_header()

    tab_labels = [
        "🔍 Single Claim",
        "📄 Full Response",
        "🧠 SHAP & LIME (XAI)",
        "📦 Batch CSV",
        "🧪 Test Suite",
        "🔧 Model Status",
        "ℹ️ About",
    ]
    tabs = st.tabs(tab_labels)

    # ---------------- Tab 1: Single Claim ----------------
    with tabs[0]:
        st.subheader("Verify a Single Claim")
        claim_text = st.text_area(
            "Enter an educational claim:",
            placeholder="e.g., A primary key cannot contain NULL values in SQL.",
            height=110,
            key="single_claim_input",
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            run_single = st.button("Verify Claim", type="primary", width="stretch", key="btn_single")
        with c2:
            if st.button("Clear", width="stretch", key="btn_clear_single"):
                st.session_state.last_result = None
                st.rerun()

        if run_single and claim_text.strip():
            with st.spinner("Verifying against knowledge base..."):
                res = DETECTOR.analyze_claim(claim_text, domain)
            st.session_state.last_result = res
            st.session_state.history.append({
                "type": "single", "text": claim_text, "domain": domain, "result": res,
            })

        if st.session_state.last_result and st.session_state.last_result.claims:
            res = st.session_state.last_result
            c = res.claims[0]
            st.markdown("---")
            st.subheader("Result")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{c.verdict}</div>"
                    f"<div class='metric-label'>Verdict</div></div>", unsafe_allow_html=True)
            with m2:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{c.confidence:.0%}</div>"
                    f"<div class='metric-label'>Confidence</div></div>", unsafe_allow_html=True)
            with m3:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{c.domain}</div>"
                    f"<div class='metric-label'>Domain</div></div>", unsafe_allow_html=True)
            with m4:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{c.method.title()}</div>"
                    f"<div class='metric-label'>Method</div></div>", unsafe_allow_html=True)

            st.markdown(verdict_badge(c.verdict), unsafe_allow_html=True)
            st.markdown("**Evidence from knowledge base:**")
            if c.evidence:
                st.info(c.evidence)
            else:
                st.warning("No matching evidence found in curriculum knowledge base.")
            st.markdown("**Explanation:**")
            st.write(c.explanation)

            with st.expander("📚 Retrieved Evidence (RAG)", expanded=False):
                if c.retrieved_candidates:
                    st.markdown("**Top retrieved sentences from curriculum knowledge base:**")
                    for i, (sent, dom, src, sc) in enumerate(c.retrieved_candidates[:5], start=1):
                        st.markdown(
                            f"""
                            <div class="evidence-box">
                                <div class="evidence-source">#{i} · Source: <code>{ihtml.escape(str(src))}</code> · Domain: <code>{ihtml.escape(str(dom))}</code> · Similarity: {sc:.3f}</div>
                                {ihtml.escape(sent)}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No retrieval candidates (rule-based fallback or no match).")

            with st.expander("🔍 Explainability (SHAP, LIME & Features)", expanded=True):
                if c.explain_html:
                    st.markdown(c.explain_html, unsafe_allow_html=True)
                if c.explain_features:
                    st.plotly_chart(
                        explainability_chart(c.explain_features),
                        width="stretch",
                        key=f"explain_single_{c.claim_id}",
                    )
                st.markdown("##### Token-Level XAI (SHAP & LIME)")
                render_xai_panel(DETECTOR, c, key_prefix=f"single_{c.claim_id}")
                if not c.explain_features and not c.explain_html:
                    st.info("Explainability not available for this prediction.")

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "📥 Download JSON",
                    data=export_json(res),
                    file_name=f"claim_{c.claim_id}.json",
                    mime="application/json",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "📥 Download CSV",
                    data=export_csv(res),
                    file_name=f"claim_{c.claim_id}.csv",
                    mime="text/csv",
                    width="stretch",
                )

    # ---------------- Tab 2: Full Response ----------------
    with tabs[1]:
        st.subheader("Analyze a Full LLM Response")
        st.caption("Paste an AI-generated response. It is decomposed into atomic claims, each verified individually at claim-level.")

        if "example_response" in st.session_state:
            st.session_state["response_input"] = st.session_state.pop("example_response")

        response_text = st.text_area(
            "Paste response here:",
            placeholder=(
                "Java supports multiple inheritance of classes through the extends keyword. "
                "A primary key can contain NULL values. "
                "Deadlock has four necessary conditions: Mutual Exclusion, Hold and Wait, "
                "No Preemption, and Circular Wait."
            ),
            height=200,
            key="response_input",
        )
        r1, r2 = st.columns([1, 1])
        with r1:
            run_response = st.button("Analyze Response", type="primary", width="stretch", key="btn_response")
        with r2:
            if st.button("Load example", width="stretch", key="btn_example"):
                st.session_state["example_response"] = (
                    "Java supports multiple inheritance of classes through the extends keyword. "
                    "A primary key can contain NULL values. "
                    "Deadlock has four necessary conditions: Mutual Exclusion, Hold and Wait, "
                    "No Preemption, and Circular Wait."
                )
                st.rerun()

        if run_response and response_text.strip():
            with st.spinner("Decomposing into claims and verifying each (claim-level RAG)..."):
                res = DETECTOR.analyze_response(response_text, domain)
            st.session_state.last_result = res
            st.session_state.history.append({
                "type": "response", "text": response_text, "domain": domain, "result": res,
            })

        if st.session_state.last_result and st.session_state.last_result.claims:
            res = st.session_state.last_result
            st.markdown("---")
            st.subheader("📊 Response-Level Metrics")

            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{res.overall_factuality:.0%}</div>"
                    f"<div class='metric-label'>Factuality Score</div></div>", unsafe_allow_html=True)
            with m2:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{res.hallucination_rate:.0%}</div>"
                    f"<div class='metric-label'>Hallucination Rate</div></div>", unsafe_allow_html=True)
            with m3:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{res.supported_count}</div>"
                    f"<div class='metric-label'>Supported</div></div>", unsafe_allow_html=True)
            with m4:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{res.contradicted_count}</div>"
                    f"<div class='metric-label'>Contradicted</div></div>", unsafe_allow_html=True)
            with m5:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{res.no_evidence_count}</div>"
                    f"<div class='metric-label'>No Evidence</div></div>", unsafe_allow_html=True)

            col_g, col_chart = st.columns([1, 1])
            with col_g:
                st.markdown("**Factuality Gauge**")
                st.plotly_chart(factuality_gauge(res.overall_factuality), width="stretch")
            with col_chart:
                st.markdown("**Claim Verdict Distribution**")
                st.plotly_chart(
                    verdict_distribution_chart(
                        res.supported_count, res.contradicted_count, res.no_evidence_count
                    ),
                    width="stretch",
                )

            st.markdown("---")
            st.subheader("🔎 Claim-Level Breakdown")
            filtered = [c for c in res.claims if c.confidence >= conf_thresh]
            st.caption(f"Showing {len(filtered)} of {len(res.claims)} claims (confidence ≥ {conf_thresh:.0%})")

            for idx, claim in enumerate(filtered, start=1):
                render_claim_card(claim, idx, detector=DETECTOR)

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "📥 Download JSON",
                    data=export_json(res),
                    file_name="response_analysis.json",
                    mime="application/json",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "📥 Download CSV",
                    data=export_csv(res),
                    file_name="response_analysis.csv",
                    mime="text/csv",
                    width="stretch",
                )

    # ---------------- Tab 3: SHAP & LIME (XAI) ----------------
    with tabs[2]:
        st.subheader("🧠 SHAP & LIME Token-Level Explainability Lab")
        st.caption(
            "Inspect which specific words in a claim drive the verifier toward Supported, Contradicted, "
            "or No Evidence using genuine Shapley values (SHAP) and local linear surrogates (LIME)."
        )

        xai_col1, xai_col2 = st.columns([2, 1])
        with xai_col1:
            default_xai_text = (
                st.session_state.xai_claim.text
                if st.session_state.xai_claim is not None
                else (
                    st.session_state.last_result.claims[0].text
                    if st.session_state.last_result and st.session_state.last_result.claims
                    else "A primary key can contain NULL values."
                )
            )
            xai_text = st.text_area(
                "Claim to explain:",
                value=default_xai_text,
                height=95,
                key="xai_lab_input",
            )
        with xai_col2:
            xai_domain = st.selectbox(
                "Domain for XAI:",
                DOMAINS,
                index=DOMAINS.index(domain) if domain in DOMAINS else 0,
                key="xai_lab_domain",
            )
            shap_evals = st.slider(
                "SHAP max evaluations",
                min_value=32,
                max_value=200,
                value=64,
                step=16,
                help="More evaluations increase Shapley precision at the cost of runtime.",
                key="xai_shap_evals",
            )
            lime_samples = st.slider(
                "LIME perturbed samples",
                min_value=40,
                max_value=240,
                value=80,
                step=20,
                help="Number of perturbed claim variants used to fit LIME's local linear model.",
                key="xai_lime_samples",
            )

        if st.button("Verify & Explain with SHAP + LIME", type="primary", width="stretch", key="btn_xai_lab"):
            if xai_text.strip():
                with st.spinner("Verifying claim and retrieving evidence..."):
                    xai_res = DETECTOR.analyze_claim(xai_text.strip(), xai_domain)
                if xai_res.claims:
                    target_claim = xai_res.claims[0]
                    st.session_state.xai_claim = target_claim
                    cache_id = f"{target_claim.claim_id}|{target_claim.method}|{hash(target_claim.text)}|{hash(target_claim.evidence)}"
                    if target_claim.evidence:
                        if _SHAP_AVAILABLE:
                            with st.spinner("Running SHAP (shap.Explainer)..."):
                                st.session_state.shap_cache[f"{cache_id}|{shap_evals}"] = DETECTOR.explain_claim_shap(
                                    target_claim, max_evals=shap_evals
                                )
                        if _LIME_AVAILABLE:
                            with st.spinner("Running LIME (LimeTextExplainer)..."):
                                st.session_state.lime_cache[f"{cache_id}|{lime_samples}|10"] = DETECTOR.explain_claim_lime(
                                    target_claim, num_samples=lime_samples, num_features=10
                                )

        active_xai_claim = st.session_state.xai_claim
        if active_xai_claim is None and st.session_state.last_result and st.session_state.last_result.claims:
            active_xai_claim = st.session_state.last_result.claims[0]

        if active_xai_claim is not None:
            st.markdown("---")
            st.markdown(
                f"**Active Claim:** {ihtml.escape(active_xai_claim.text)}  &nbsp; "
                f"{verdict_badge(active_xai_claim.verdict)}  "
                f"<span class='method-chip'>{active_xai_claim.method.title()} · {active_xai_claim.confidence:.0%}</span>",
                unsafe_allow_html=True,
            )
            if active_xai_claim.evidence:
                st.info(f"**Retrieved Evidence ({active_xai_claim.source_document}):** {active_xai_claim.evidence}")
            render_xai_panel(
                DETECTOR,
                active_xai_claim,
                key_prefix=f"xai_lab_{active_xai_claim.claim_id}",
                shap_max_evals=shap_evals,
                lime_num_samples=lime_samples,
                lime_num_features=10,
            )

    # ---------------- Tab 4: Batch CSV ----------------
    with tabs[3]:
        st.subheader("Batch Evaluation on Uploaded CSV")
        st.caption("CSV must contain a `claim_text` column. Optional: `domain`, `ground_truth`.")

        uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="batch_uploader")
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
                st.write("Preview:", df.head())
                if "claim_text" not in df.columns:
                    st.error("CSV must contain a 'claim_text' column.")
                else:
                    if st.button("Run batch verification", type="primary", width="stretch", key="btn_batch"):
                        results = []
                        progress = st.progress(0)
                        total = len(df)
                        for i, (_, row) in enumerate(df.iterrows(), start=1):
                            dom = str(row.get("domain", domain))
                            res = DETECTOR.analyze_claim(str(row["claim_text"]), dom)
                            c = res.claims[0] if res.claims else None
                            results.append({
                                "claim_text": row["claim_text"],
                                "domain": dom,
                                "verdict": c.verdict if c else "No Evidence",
                                "confidence": c.confidence if c else 0.0,
                                "method": c.method if c else "rule",
                                "retrieval_score": c.retrieval_score if c else 0.0,
                                "ground_truth": row.get("ground_truth", ""),
                            })
                            progress.progress(i / total)
                        progress.empty()
                        res_df = pd.DataFrame(results)
                        st.success(f"Verified {len(res_df)} claims.")
                        st.dataframe(res_df, width="stretch", height=400)

                        if "ground_truth" in df.columns and df["ground_truth"].notna().any():
                            gt = df["ground_truth"].fillna("").astype(str).tolist()
                            pred = res_df["verdict"].tolist()
                            labels = ["Supported", "Contradicted", "No Evidence"]
                            matches = sum(1 for t, p in zip(gt, pred) if t == p)
                            acc = matches / len(gt) if gt else 0
                            st.metric("Accuracy", f"{acc:.2%}")
                            for label in labels:
                                tp = sum(1 for t, p in zip(gt, pred) if t == label and p == label)
                                fp = sum(1 for t, p in zip(gt, pred) if t != label and p == label)
                                fn = sum(1 for t, p in zip(gt, pred) if t == label and p != label)
                                prec = tp / (tp + fp) if (tp + fp) else 0
                                rec = tp / (tp + fn) if (tp + fn) else 0
                                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
                                st.write(f"**{label}** — Precision: {prec:.2f}, Recall: {rec:.2f}, F1: {f1:.2f}")

                        st.download_button(
                            "📥 Download results (CSV)",
                            data=res_df.to_csv(index=False).encode("utf-8"),
                            file_name="batch_results.csv",
                            mime="text/csv",
                            width="stretch",
                        )
            except Exception as e:
                st.error(f"Error reading CSV: {e}")

    # ---------------- Tab 5: Test Suite ----------------
    with tabs[4]:
        st.subheader("Built-in Test Suite")
        st.caption("Validates the detector against known-good test cases.")

        if TEST_CASES_JSON.exists():
            test_cases = json.loads(TEST_CASES_JSON.read_text(encoding="utf-8"))["test_cases"]
            st.write(f"Loaded {len(test_cases)} test cases.")

            if st.button("Run all tests", type="primary", width="stretch", key="btn_tests"):
                passed = 0
                failed = 0
                rows = []
                prog = st.progress(0)
                for i, tc in enumerate(test_cases, start=1):
                    if "input_response" in tc:
                        res = DETECTOR.analyze_response(tc["input_response"], tc["domain"])
                        supported = sum(1 for c in res.claims if c.verdict == "Supported")
                        contradicted = sum(1 for c in res.claims if c.verdict == "Contradicted")
                        ok = (
                            supported == tc.get("expected_supported_count", supported) and
                            contradicted == tc.get("expected_contradicted_count", contradicted)
                        )
                        rows.append({
                            "ID": tc["id"], "Type": "Response",
                            "Expected": f"S:{tc.get('expected_supported_count','-')} C:{tc.get('expected_contradicted_count','-')}",
                            "Got": f"S:{supported} C:{contradicted}",
                            "Status": "✅ PASS" if ok else "❌ FAIL",
                        })
                    else:
                        res = DETECTOR.analyze_claim(tc["input_claim"], tc["domain"])
                        pred = res.claims[0].verdict if res.claims else "No Evidence"
                        conf = res.claims[0].confidence if res.claims else 0.0
                        ok = (
                            pred == tc["expected_verdict"] and
                            conf >= tc.get("expected_confidence_min", 0.0)
                        )
                        rows.append({
                            "ID": tc["id"], "Type": "Claim",
                            "Expected": tc["expected_verdict"],
                            "Got": f"{pred} ({conf:.2f})",
                            "Status": "✅ PASS" if ok else "❌ FAIL",
                        })
                    if ok:
                        passed += 1
                    else:
                        failed += 1
                    prog.progress(i / len(test_cases))
                prog.empty()
                st.metric("Tests Passed", f"{passed}/{passed + failed}")
                st.dataframe(pd.DataFrame(rows), width="stretch")
                if failed == 0:
                    st.success("All tests passed! ✅")
                else:
                    st.error(f"{failed} test(s) failed.")
        else:
            st.warning("test_cases.json not found.")

    # ---------------- Tab 6: Model Status ----------------
    with tabs[5]:
        st.subheader("Model Status & Configuration")
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.markdown(
                f"<div class='metric-card'><div class='metric-value'>{'✅ Yes' if _TRANSFORMERS_AVAILABLE else '❌ No'}</div>"
                f"<div class='metric-label'>Transformers</div></div>", unsafe_allow_html=True)
        with col_b:
            st.markdown(
                f"<div class='metric-card'><div class='metric-value'>{'✅ ' + (_SHAP_VERSION or 'Yes') if _SHAP_AVAILABLE else '❌ No'}</div>"
                f"<div class='metric-label'>SHAP Library</div></div>", unsafe_allow_html=True)
        with col_c:
            st.markdown(
                f"<div class='metric-card'><div class='metric-value'>{'✅ ' + (_LIME_VERSION or 'Yes') if _LIME_AVAILABLE else '❌ No'}</div>"
                f"<div class='metric-label'>LIME Library</div></div>", unsafe_allow_html=True)
        with col_d:
            st.markdown(
                f"<div class='metric-card'><div class='metric-value'>{st.session_state.detector_mode.title()}</div>"
                f"<div class='metric-label'>Current Mode</div></div>", unsafe_allow_html=True)

        status = st.session_state.model_status
        if status:
            st.markdown("### Component Status")
            sc1, sc2 = st.columns(2)
            with sc1:
                embed_ok = status.get("embed_ready", False)
                chip_cls = "status-ok" if embed_ok else ("status-wait" if status.get("embed_error") == "not initialized" else "status-err")
                st.markdown(
                    f"<div class='status-chip {chip_cls}'>"
                    f"{'✅' if embed_ok else '⚠️'} Embedding model: {'Loaded' if embed_ok else 'Not ready'}"
                    f"</div>", unsafe_allow_html=True)
                if status.get("embed_error") and status.get("embed_error") != "not initialized":
                    st.caption(f"Error: {status['embed_error']}")
            with sc2:
                nli_ok = status.get("nli_ready", False)
                chip_cls = "status-ok" if nli_ok else ("status-wait" if status.get("nli_error") == "not initialized" else "status-err")
                st.markdown(
                    f"<div class='status-chip {chip_cls}'>"
                    f"{'✅' if nli_ok else '⚠️'} NLI model (DeBERTa-MNLI): {'Loaded' if nli_ok else 'Not ready'}"
                    f"</div>", unsafe_allow_html=True)
                if status.get("nli_error") and status.get("nli_error") != "not initialized":
                    st.caption(f"Error: {status['nli_error']}")

        st.markdown("### Knowledge Base")
        for p in sorted(KB_DIR.glob("*.txt")):
            st.markdown(
                f"<div class='domain-pill'>{p.name}</div>", unsafe_allow_html=True
            )
            st.caption(f"{p.stat().st_size:,} bytes")

        st.info(
            "Models are downloaded from HuggingFace on first use and cached locally (~150–300 MB). "
            "After the first download, the app works fully offline — no API key or credit card required. "
            "Use 'Rule-based' mode for instant startup without downloads."
        )

    # ---------------- Tab 7: About ----------------
    with tabs[6]:
        st.subheader("About, Datasets & References")
        st.markdown("### The Problem")
        st.write(
            "LLMs hallucinate — generating factually incorrect or ungrounded information. In education, "
            "a single incorrect fact can create student misconceptions. Response-level evaluation cannot isolate "
            "which specific facts are wrong. **Claim-level detection** decomposes responses into atomic, "
            "verifiable propositions and validates each against a trusted knowledge base."
        )

        st.markdown("### Framework: Retrieval-Augmented Verification")
        st.write(
            "This project implements a **Retrieval-Augmented Verification Framework**: each claim is decomposed, "
            "relevant evidence is retrieved from a domain-specific curriculum knowledge base (RAG), and an "
            "NLI-style verifier classifies the claim as Supported / Contradicted / No Evidence with full "
            "explainability."
        )

        st.markdown("### Supported Domains")
        domain_rows = [
            {"Domain": "STEM", "Topics": "Physics, Chemistry, Biology, Mathematics", "File": "stem.txt"},
            {"Domain": "History", "Topics": "Ancient & Modern world history", "File": "history.txt"},
            {"Domain": "Medicine", "Topics": "Anatomy, Pharmacology, Clinical, Research", "File": "medicine.txt"},
            {"Domain": "Programming", "Topics": "Python, Algorithms, Software Engineering", "File": "programming.txt"},
            {"Domain": "DBMS", "Topics": "SQL, Normalization, ACID, Joins, Transactions, ER Modeling", "File": "dbms.txt"},
            {"Domain": "Java", "Topics": "JVM, OOP, Collections, Exception Handling, Threads", "File": "java.txt"},
            {"Domain": "Operating Systems", "Topics": "Processes, Scheduling, Deadlock, Memory, File Systems", "File": "os.txt"},
            {"Domain": "Data Structures & Algorithms", "Topics": "Arrays, Lists, Trees, Graphs, Sorting, NP-completeness", "File": "ds_algos.txt"},
        ]
        st.dataframe(pd.DataFrame(domain_rows), width="stretch")

        st.markdown("### Integrated Datasets")
        ds_df = pd.DataFrame([
            {"Dataset": "Custom Educational Claims", "Domain": "All 8 subjects", "Size": "200 claims", "Purpose": "End-to-end claim-level testing"},
            {"Dataset": "FEVER", "Domain": "General Fact Verification", "Size": "185K claims", "Purpose": "Train/evaluate NLI verifier"},
            {"Dataset": "SciQ", "Domain": "Science QA", "Size": "13K pairs", "Purpose": "Science domain verification"},
            {"Dataset": "TruthfulQA", "Domain": "General / Adversarial", "Size": "817 questions", "Purpose": "Robustness vs misconceptions"},
            {"Dataset": "PubMedQA", "Domain": "Medicine", "Size": "1K expert-annotated", "Purpose": "Medical claim verification"},
        ])
        st.dataframe(ds_df, width="stretch")

        st.markdown("### Key Research Findings")
        for k, v in [
            ("Post-test accuracy", "68.4% → 81.2% with EduGuard (programming education pilot)"),
            ("Student over-reliance on AI", "38% → 17%"),
            ("STEM hallucination reduction", "> 90% with MARCH multi-agent verification"),
            ("Citation fabrication", "up to 55% in GPT-3.5; DOI hallucinations up to 89.4% in humanities"),
            ("GenEdu framework", "60.8% hallucination reduction, 344.5% faithfulness increase"),
        ]:
            st.write(f"• **{k}:** {v}")

        st.markdown("### References")
        for r in [
            "Hossain et al., EduGuard: A Safe RAG-Based LLM Tutor for Programming Education, arXiv:2607.15738, 2026",
            "Reza et al., Small Models, Big Support, arXiv:2506.05925, 2025",
            "Zhao et al., Ontology-Aware RAG for Cybersecurity Education, arXiv:2412.14191, 2024",
            "Li et al., MARCH: Multi-Agent Reinforced Check for Hallucination, ACL 2026",
            "Colson & Ballard, Teaching Hallucination Literacy in Medical Education, Springer, 2026",
            "Dong et al., KG-RAG: Adaptive AI Tutor, arXiv:2311.17696, 2023",
            "Thorne et al., FEVER: Fact Extraction and VERification, ACL 2018",
        ]:
            st.write(f"• {r}")

    st.markdown("---")
    st.markdown(
        "<div class='footer'>Claim-Level Hallucination Detection in Educational Language Models<br>"
        "A Retrieval-Augmented Verification Framework • Local models, no API key</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
