"""
Clinical RAG — Web Interface
Upload a clinical PDF and ask questions about it using AI.
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

from rag_pipeline import ClinicalRAG, RAGConfig

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Clinical RAG — Ask Your Documents",
    page_icon="🏥",
    layout="centered",
)

st.title("🏥 Clinical Document Q&A")
st.caption("Upload a clinical PDF and ask questions about it. Answers are grounded in the document — the AI will not guess.")

# ── Session state ─────────────────────────────────────────────────────────────

if "rag" not in st.session_state:
    st.session_state.rag = None
if "history" not in st.session_state:
    st.session_state.history = []
if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False

# ── Sidebar — config ──────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Your OpenAI API key. Never stored or logged."
    )

    model = st.selectbox(
        "Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        help="gpt-4o-mini is cheapest and fast enough for most documents"
    )

    chunk_size = st.slider("Chunk size", 200, 1000, 500, 50,
        help="Smaller chunks = more precise retrieval. Larger = more context per chunk.")

    retrieval_k = st.slider("Sources to retrieve", 2, 8, 4,
        help="How many document chunks to retrieve per question")

    st.divider()
    st.caption("Built by [Monika Sonnad Math](https://linkedin.com/in/monika-sonnadmath)")
    st.caption("[GitHub](https://github.com/Monika-Sonnadmath/clinical-rag)")

# ── Main — file upload ────────────────────────────────────────────────────────

uploaded_file = st.file_uploader(
    "Upload a clinical PDF",
    type=["pdf"],
    help="Discharge summaries, referral letters, clinical guidelines — any PDF works"
)

if uploaded_file and api_key:
    if not st.session_state.doc_loaded:
        with st.spinner("Reading and indexing document..."):
            os.environ["OPENAI_API_KEY"] = api_key

            # Save to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            config = RAGConfig(
                model=model,
                chunk_size=chunk_size,
                retrieval_k=retrieval_k,
            )

            rag = ClinicalRAG(config=config)
            chunks = rag.load_documents(tmp_path)

            st.session_state.rag = rag
            st.session_state.doc_loaded = True
            st.session_state.history = []

        st.success(f"✓ Document indexed — {chunks} chunks ready")

elif uploaded_file and not api_key:
    st.warning("Please enter your OpenAI API key in the sidebar to continue.")

# ── Main — Q&A ────────────────────────────────────────────────────────────────

if st.session_state.doc_loaded and st.session_state.rag:

    st.divider()
    st.subheader("Ask a question")

    # Quick question suggestions
    st.caption("Try asking:")
    cols = st.columns(3)
    suggestions = [
        "What medications are mentioned?",
        "What is the diagnosis?",
        "What follow-up is recommended?",
    ]
    for col, suggestion in zip(cols, suggestions):
        if col.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion

    question = st.text_input(
        "Your question",
        placeholder="e.g. What was the patient's blood pressure?",
        key="question_input"
    )

    # Handle suggestion clicks
    if "pending_question" in st.session_state:
        question = st.session_state.pending_question
        del st.session_state.pending_question

    if question:
        with st.spinner("Searching document and generating answer..."):
            response = st.session_state.rag.ask(question)

        # Answer
        confidence_colour = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(response.confidence, "⚪")
        st.markdown(f"**Answer** {confidence_colour}")
        st.markdown(response.answer)

        if response.sources:
            with st.expander("📄 Source documents"):
                for source in response.sources:
                    st.caption(source)

        # Add to history
        st.session_state.history.append({
            "question": question,
            "answer": response.answer,
            "confidence": response.confidence,
        })

    # History
    if st.session_state.history:
        st.divider()
        st.subheader("Previous questions")
        for item in reversed(st.session_state.history[:-1]):
            with st.expander(f"Q: {item['question']}"):
                st.markdown(item["answer"])

elif not uploaded_file:
    st.info("Upload a PDF to get started.")

# ── Reset button ──────────────────────────────────────────────────────────────

if st.session_state.doc_loaded:
    if st.button("🔄 Load a different document"):
        st.session_state.rag = None
        st.session_state.doc_loaded = False
        st.session_state.history = []
        st.rerun()
