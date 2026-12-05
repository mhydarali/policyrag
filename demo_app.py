"""Focused, phone-friendly PolicyRAG demonstration over synthetic policies."""

from __future__ import annotations

import html
import re

import streamlit as st

from src.answering import (
    RAG_MODE,
    STRICT_MODE,
    AnswerResult,
    answer_rag_synthesis,
    answer_strict_retrieval,
)
from src.config import DEFAULT_RELEVANCE_THRESHOLD, DEFAULT_TOP_K, FAISS_INDEX_DIR, MOCK_POLICY_DIR
from src.indexing import build_faiss_index, index_exists, list_policy_pdfs, read_index_manifest
from src.ollama_client import select_ollama_model


EXAMPLES = {
    "AI and client data": "Can employees paste confidential client data into a public AI assistant, and what should they do if they accidentally do?",
    "Corporate onboarding": "What documents are required for corporate onboarding?",
    "Client data": "What are the rules for confidential client data?",
    "No supporting policy": "What is the cafeteria lunch menu next Tuesday?",
}
DEMO_MODEL = "qwen2.5:3b"
STYLES = """
<style>
  :root { --ink:#19352f; --muted:#627a70; --line:#dce6de; --accent:#1d5a47; --soft:#f2f6f0; }
  .stApp { background:#fcfdfb; color:var(--ink); }
  section.stMain [data-testid="stMainBlockContainer"] { max-width:850px; padding-top:1.3rem; padding-bottom:3rem; }
  header[data-testid="stHeader"] { display:none; }
  #MainMenu, footer { visibility:hidden; }
  .pr-brand { display:flex; align-items:center; gap:10px; font-weight:750; font-size:22px;
    letter-spacing:-.9px; color:var(--ink); margin:0 0 1.7rem; }
  .pr-mark { width:31px; height:31px; display:grid; place-items:center; border-radius:8px;
    background:var(--ink); color:white; font-size:14px; letter-spacing:0; }
  .pr-brand small { margin-left:auto; color:#6b8174; font-size:10px; font-weight:650;
    letter-spacing:1.1px; text-transform:uppercase; }
  .pr-kicker { color:#5c8069; font-size:11px; letter-spacing:2.2px; font-weight:700;
    text-transform:uppercase; margin:0 0 8px; }
  .pr-hero h1 { color:var(--ink); font-size:clamp(2.2rem,5vw,3.55rem); line-height:1.07;
    letter-spacing:-2.2px; font-weight:680; margin:.45rem 0 .7rem; }
  .pr-hero p { color:var(--muted); font-size:15px; line-height:1.65;
    margin:0 0 1.3rem; max-width:670px; }
  .pr-meta { display:flex; flex-wrap:wrap; gap:8px 18px; border-top:1px solid var(--line);
    border-bottom:1px solid var(--line); padding:12px 0; margin:0 0 1.25rem;
    color:#5f796c; font-size:12px; }
  .pr-meta b { color:var(--ink); font-weight:650; }
  .pr-label { display:block; color:#58725f; font-size:11px; text-transform:uppercase;
    letter-spacing:1.5px; font-weight:700; margin:1.2rem 0 .35rem; }
  .pr-note { color:#728479; font-size:12px; line-height:1.55; margin:.2rem 0 .8rem; }
  .pr-section { margin:1.55rem 0 .75rem; }
  .pr-section h2 { color:var(--ink); font-size:24px; letter-spacing:-.7px; margin:.15rem 0 .25rem; }
  .pr-section p { color:var(--muted); font-size:13px; margin:.1rem 0 0; line-height:1.55; }
  .pr-result-head { display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px;
    align-items:center; margin:1.65rem 0 .7rem; }
  .pr-result-head h2 { margin:0; color:var(--ink); font-size:24px; letter-spacing:-.6px; }
  .pr-tag { background:#e7f0e6; border-radius:6px; padding:5px 8px; color:#406e4e;
    font-size:11px; font-weight:700; }
  .pr-tag.warning { background:#f8efdc; color:#8a6833; }
  .pr-source { border-top:1px solid var(--line); padding:10px 0; color:#405d4b;
    font-size:12px; line-height:1.55; }
  .pr-source strong { color:var(--ink); }
  .pr-process { margin:1.7rem 0 .7rem; padding-top:1.1rem; border-top:1px solid var(--line); }
  .pr-process h2 { font-size:20px; letter-spacing:-.5px; margin:0 0 .85rem; }
  .pr-process-row { display:grid; grid-template-columns:25px minmax(0,1fr); gap:11px;
    padding:8px 0; border-top:1px solid #eaf0e9; color:#526c5d; font-size:12px; line-height:1.5; }
  .pr-process-row b { color:#3f6b4b; }
  .pr-process-row strong { color:var(--ink); font-weight:650; }
  .pr-footer { border-top:1px solid var(--line); padding-top:14px; margin-top:1.8rem;
    color:#78897e; font-size:11px; line-height:1.5; }
  .stTextArea textarea, .stSelectbox div[data-baseweb="select"] { border-radius:8px; }
  .stTextArea textarea { min-height:96px; }
  .stButton > button[kind="primary"] { background:var(--accent); border-color:var(--accent);
    border-radius:8px; min-height:45px; font-weight:650; }
  .stButton > button[kind="primary"]:hover { background:#164a3b; border-color:#164a3b; }
  div[data-testid="stRadio"] > label { font-size:12px; color:var(--muted); }
  div[data-testid="stExpander"] { border-color:var(--line); border-radius:9px; }
  @media (max-width:600px) {
    section.stMain [data-testid="stMainBlockContainer"] { padding:1rem 1.1rem 2.5rem; }
    .pr-brand { margin-bottom:1.25rem; font-size:20px; }
    .pr-brand small { font-size:9px; letter-spacing:.5px; }
    .pr-hero h1 { font-size:2.3rem; letter-spacing:-1.5px; }
    .pr-hero p { font-size:13px; }
    .pr-meta { font-size:11px; gap:6px 12px; }
  }
</style>
"""


def choose_example() -> None:
    st.session_state.question = EXAMPLES[st.session_state.example]
    st.session_state.last_result = None


def initialize() -> None:
    st.session_state.setdefault("example", next(iter(EXAMPLES)))
    st.session_state.setdefault("question", EXAMPLES[st.session_state.example])
    st.session_state.setdefault("last_result", None)
    if "answer_style" not in st.session_state:
        st.session_state.answer_style = "AI answer" if select_ollama_model(preferred_model=DEMO_MODEL).selected_model else "Direct excerpts"


def answer(question: str, style: str) -> AnswerResult:
    if style == "Direct excerpts":
        return answer_strict_retrieval(question, DEFAULT_TOP_K, DEFAULT_RELEVANCE_THRESHOLD)
    return answer_rag_synthesis(question, DEFAULT_TOP_K, DEFAULT_RELEVANCE_THRESHOLD, model=DEMO_MODEL)


def render_answer(result: AnswerResult) -> None:
    style = "warning" if result.refused else ""
    label = "Insufficient evidence" if result.refused else (
        "AI answer with checked citations" if result.mode == RAG_MODE else "Direct source excerpts"
    )
    st.markdown(
        f'<div class="pr-result-head"><h2>Answer</h2><span class="pr-tag {style}">{label}</span></div>',
        unsafe_allow_html=True,
    )
    if result.message and not result.message.startswith("Selected Ollama model:"):
        st.info(result.message)
    if result.refused:
        st.warning(result.answer)
    else:
        with st.container(border=True):
            st.markdown(re.sub(r"(?m)^\s*•\s*", "- ", result.answer))

    if result.citations:
        st.markdown('<span class="pr-label">Sources used in the answer</span>', unsafe_allow_html=True)
        cited = {chunk.citation: chunk for chunk in result.retrieved_chunks}
        source_ids = {
            chunk.citation: index
            for index, chunk in enumerate(
                (chunk for chunk in result.retrieved_chunks if chunk.relevance_score >= DEFAULT_RELEVANCE_THRESHOLD),
                start=1,
            )
        }
        for fallback_id, citation in enumerate(result.citations, start=1):
            chunk = cited[citation]
            source_id = source_ids.get(citation, fallback_id)
            st.markdown(
                f'<div class="pr-source"><strong>[{source_id}] '
                f'{html.escape(str(chunk.metadata.get("document_name", "Policy document")))}</strong>'
                f'<br>{html.escape(citation)}</div>',
                unsafe_allow_html=True,
            )

    with st.expander(f"Inspect retrieved evidence ({len(result.retrieved_chunks)} passages)"):
        st.caption("Similarity scores rank search results. They are not probabilities of correctness.")
        for chunk in result.retrieved_chunks:
            status = "Used" if chunk.citation in result.citations else "Retrieved"
            st.markdown(f"**{status} · {chunk.citation}**")
            st.caption(f"Similarity {chunk.relevance_score:.2f}")
            st.write(chunk.text)
            st.divider()

    if result.message.startswith("The model response had no valid retrieved citation"):
        model_step = "The local model ran, but its citation check failed; direct excerpts replaced its answer."
    elif result.refused and not result.message:
        model_step = "The evidence gate refused the question before calling a model."
    elif result.refused:
        model_step = "The local model was unavailable; no generated answer is shown."
    elif result.mode == RAG_MODE and result.model:
        model_step = f"Local Ollama model ({result.model}) drafts the answer; source IDs are checked against retrieved passages."
    else:
        model_step = "Direct excerpts are returned without a model call."
    st.markdown(
        '<div class="pr-process"><h2>How it worked</h2>'
        '<div class="pr-process-row"><b>01</b><span><strong>Ingest</strong> · Six synthetic PDFs become searchable passages.</span></div>'
        '<div class="pr-process-row"><b>02</b><span><strong>Retrieve</strong> · Local embeddings and FAISS find relevant passages.</span></div>'
        '<div class="pr-process-row"><b>03</b><span><strong>Check evidence</strong> · Weak matches trigger a refusal before generation.</span></div>'
        f'<div class="pr-process-row"><b>04</b><span><strong>Answer</strong> · {html.escape(model_step)}</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="PolicyRAG · Cited policy answers", page_icon="📄", layout="centered", initial_sidebar_state="collapsed")
    initialize()
    st.markdown(STYLES, unsafe_allow_html=True)
    manifest = read_index_manifest()
    selection = select_ollama_model(preferred_model=DEMO_MODEL)
    st.markdown(
        '<div class="pr-brand"><span class="pr-mark">P</span><span>PolicyRAG</span>'
        '<small>LOCAL DOCUMENT INTELLIGENCE</small></div>'
        '<div class="pr-hero"><div class="pr-kicker">Synthetic enterprise policy demo</div>'
        '<h1>Find the rule.<br>Show the source.</h1>'
        '<p>Ask a policy question and inspect the exact document passages behind the answer.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="pr-meta">'
        f'<span><b>{len(list_policy_pdfs(MOCK_POLICY_DIR))}</b> fictional policies</span>'
        f'<span><b>{manifest.get("chunk_count", "—") if manifest else "—"}</b> indexed passages</span>'
        f'<span><b>{"Local AI ready" if selection.selected_model else "Retrieval only"}</b></span>'
        '</div>',
        unsafe_allow_html=True,
    )

    if not index_exists(FAISS_INDEX_DIR):
        st.error("The local policy index is missing. Build it in Technical details below.")

    st.selectbox("Try a question", list(EXAMPLES), key="example", on_change=choose_example)
    st.text_area("Policy question", key="question", height=105)
    st.radio("Answer style", ["AI answer", "Direct excerpts"], key="answer_style", horizontal=True)
    ask = st.button("Find answer", type="primary", use_container_width=True, disabled=not index_exists(FAISS_INDEX_DIR))
    st.markdown('<div class="pr-note">The default AI answer uses a model running on this computer. Direct excerpts work without it.</div>', unsafe_allow_html=True)

    if ask:
        question = st.session_state.question.strip()
        if not question:
            st.warning("Enter a policy question first.")
        else:
            try:
                with st.spinner("Searching policies and checking evidence…"):
                    st.session_state.last_result = answer(question, st.session_state.answer_style)
            except Exception as exc:
                st.error(f"The local workflow could not finish: {exc}")

    result = st.session_state.last_result
    if result:
        render_answer(result)
    else:
        st.markdown(
            '<div class="pr-section"><h2>What this demonstrates</h2>'
            '<p>Semantic retrieval, an evidence threshold, local AI synthesis, exact citation checks, and a refusal when the documents do not support an answer.</p></div>',
            unsafe_allow_html=True,
        )

    with st.expander("Technical details and document library"):
        st.write(
            f"Index: {manifest.get('chunk_count', 'not built') if manifest else 'not built'} passages, "
            f"{DEFAULT_TOP_K} retrieved per question, relevance threshold {DEFAULT_RELEVANCE_THRESHOLD:.2f}."
        )
        st.write(f"Local model: {selection.selected_model or 'unavailable'}")
        st.write("Policies: " + ", ".join(path.stem.replace("_", " ") for path in list_policy_pdfs(MOCK_POLICY_DIR)))
        if st.button("Rebuild local index"):
            with st.spinner("Rebuilding the index from synthetic PDFs…"):
                built = build_faiss_index(force=True)
            st.success(f"Indexed {built.chunk_count} passages from {built.pdf_count} PDFs.")
            st.rerun()

    st.markdown(
        '<div class="pr-footer">Fictional documents only · No private company data · '
        'Local embeddings and model · Source labels checked, claims still require human review</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
