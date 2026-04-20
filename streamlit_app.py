import base64
import os
import tempfile

import streamlit as st

from agents.orchestrator_agent import orchestrator_agent
from config import validate_config


st.set_page_config(
    page_title="RAG System with Modular Multi-Agent Architecture and Verification",
    page_icon="📚",
    layout="wide",
)


def get_base64_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()


background_path = r"C:\Users\user\Desktop\IIT.jpg"  # change if needed
background_base64 = get_base64_image(background_path) if os.path.exists(background_path) else ""

st.markdown(
    f"""
    <style>
    .stApp {{
        background-image:
            linear-gradient(-45deg,
                rgba(37, 99, 235, 0.30),
                rgba(234, 179, 8, 0.26),
                rgba(239, 68, 68, 0.24),
                rgba(16, 185, 129, 0.24),
                rgba(168, 85, 247, 0.24),
                rgba(244, 114, 182, 0.24),
                rgba(6, 182, 212, 0.24)),
            linear-gradient(rgba(255,255,255,0.62), rgba(255,255,255,0.62)),
            url("data:image/jpg;base64,{background_base64}");
        background-size: 500% 500%, cover, cover;
        background-position: 0% 50%, center, center;
        background-attachment: fixed;
        animation: rainbowShift 18s ease infinite;
    }}

    @keyframes rainbowShift {{
        0% {{ background-position: 0% 50%, center, center; }}
        25% {{ background-position: 50% 50%, center, center; }}
        50% {{ background-position: 100% 50%, center, center; }}
        75% {{ background-position: 50% 50%, center, center; }}
        100% {{ background-position: 0% 50%, center, center; }}
    }}

    .block-container {{
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1150px;
    }}

    .main-title {{
        text-align: center;
        color: #081226;
        font-size: 2.8rem;
        font-weight: 900;
        letter-spacing: 0.3px;
        margin-bottom: 0.25rem;
        text-shadow: 0 2px 10px rgba(255,255,255,0.55);
    }}

    .sub-title {{
        text-align: center;
        color: #172554;
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 2rem;
        text-shadow: 0 1px 8px rgba(255,255,255,0.45);
    }}

    .panel {{
        background: rgba(255, 255, 255, 0.72);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.38);
        border-radius: 22px;
        padding: 1.5rem;
        box-shadow: 0 14px 36px rgba(15, 23, 42, 0.18);
        margin-bottom: 1.25rem;
    }}

    label, .stRadio label, .stTextInput label, .stFileUploader label {{
        color: #0f172a !important;
        font-weight: 800 !important;
        font-size: 1rem !important;
    }}

    .stTextInput input {{
        background: rgba(255,255,255,0.95) !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 14px !important;
        font-weight: 700 !important;
    }}

    .stTextInput input::placeholder {{
        color: #64748b !important;
        font-weight: 500 !important;
    }}

    .stFileUploader section {{
        background: rgba(255,255,255,0.94) !important;
        border: 1px dashed #94a3b8 !important;
        border-radius: 14px !important;
    }}

    .stButton > button {{
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 0.7rem 1.35rem !important;
        font-weight: 800 !important;
        font-size: 1rem !important;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.25);
    }}

    .stButton > button:hover {{
        background: linear-gradient(135deg, #1d4ed8, #1e40af) !important;
    }}

    h3 {{
        color: #081226 !important;
        font-weight: 900 !important;
        font-size: 2rem !important;
        margin-bottom: 0.8rem !important;
        text-shadow: 0 1px 6px rgba(255,255,255,0.32);
    }}

    [data-testid="stMarkdownContainer"] p {{
        color: #0f172a !important;
        font-size: 1.08rem !important;
        line-height: 1.85 !important;
        font-weight: 650 !important;
    }}

    [data-testid="stRadio"] div {{
        color: #0f172a !important;
        font-weight: 700 !important;
    }}

    .metric-text {{
        color: #0b1324;
        font-size: 1.05rem;
        font-weight: 750;
        line-height: 1.8;
    }}

    .answer-text {{
        color: #081226;
        font-size: 1.14rem;
        line-height: 1.95;
        font-weight: 800;
    }}

    .summary-text {{
        color: #0f172a;
        font-size: 1.08rem;
        line-height: 1.88;
        font-weight: 700;
    }}

    .verification-text {{
        color: #0f172a;
        font-size: 1.05rem;
        line-height: 1.82;
        font-weight: 700;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">RAG System </div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">with Modular Multi-Agent Architecture and Verification</div>',
    unsafe_allow_html=True,
)


def _save_uploaded_file(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1] or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        return tmp_file.name


def main():
    try:
        validate_config()
    except ValueError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    with st.container():
        st.markdown('<div class="panel">', unsafe_allow_html=True)

        source_type_ui = st.radio("Choose source type", ["PDF", "URL"], horizontal=True)

        source_type = None
        source_value = None

        if source_type_ui == "PDF":
            uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
            if uploaded_file is not None:
                source_type = "pdf"
                source_value = _save_uploaded_file(uploaded_file)
                st.success("PDF uploaded successfully.")
        else:
            url = st.text_input("Enter URL", placeholder="https://example.com")
            if url.strip():
                source_type = "url"
                source_value = url.strip()

        query = st.text_input("Ask a question", placeholder="What is RAG?")
        run_query = st.button("Run Query")

        st.markdown('</div>', unsafe_allow_html=True)

    if run_query:
        if not source_type or not source_value:
            st.warning("Please provide a valid source first.")
            st.stop()

        if not query.strip():
            st.warning("Please enter a question.")
            st.stop()

        with st.spinner("Running RAG pipeline..."):
            result = orchestrator_agent(query.strip(), source_type, source_value)

        if "error" in result:
            st.error(result["error"])
            st.stop()

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("### Summary")
            st.markdown(f'<div class="summary-text">{result.get("summary", "")}</div>', unsafe_allow_html=True)

            st.markdown("### Answer")
            st.markdown(f'<div class="answer-text">{result.get("answer", "")}</div>', unsafe_allow_html=True)

            st.markdown("### Verification Details")
            st.markdown(f'<div class="verification-text">{result.get("verification", "")}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("### Verification")
            st.markdown(f'<div class="metric-text">{result.get("status", "N/A")}</div>', unsafe_allow_html=True)

            st.markdown("### Confidence")
            st.markdown(f'<div class="metric-text">{result.get("confidence", "N/A")}</div>', unsafe_allow_html=True)

            metrics = result.get("metrics", {})
            if metrics:
                st.markdown("### Metrics")
                st.markdown(f'<div class="metric-text">Retrieval: {metrics.get("retrieval_ms", 0)} ms</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-text">Summary: {metrics.get("summary_ms", 0)} ms</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-text">Generation: {metrics.get("generation_ms", 0)} ms</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-text">Verification: {metrics.get("verification_ms", 0)} ms</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-text">Total: {metrics.get("total_ms", 0)} ms</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-text">Chunks: {metrics.get("retrieved_chunks", 0)}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="metric-text">Retries: {metrics.get("retries", 0)}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
