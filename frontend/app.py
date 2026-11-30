

import sys
from pathlib import Path

import streamlit as st
from langchain_core.documents import Document

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.rag.vectorstore import load_vector_store
from backend.rag.hybrid_search import build_bm25_index, hybrid_search
from backend.rag.reranking import rerank_documents
from backend.rag.generation import generate_answer
from backend.rag.comparison import (
    get_available_papers,
    compare_research_papers,
)


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Research Paper Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# DESIGN SYSTEM
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #F4F6FA;
}

.block-container {
    max-width: 1600px;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #142238;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] .stButton button {
    background: #243A56;
    color: white;
    border: 1px solid #344B68;
    border-radius: 9px;
}

[data-testid="stSidebar"] .stButton button:hover {
    background: #315477;
    border-color: #6BA5DB;
}

.topbar {
    background: white;
    padding: 14px 20px;
    border: 1px solid #E5EAF1;
    border-radius: 12px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.hero {
    background: linear-gradient(120deg, #142D4C, #285783);
    padding: 27px;
    border-radius: 15px;
    color: white;
    margin-bottom: 20px;
}

.hero h1 {
    color: white;
    margin-bottom: 5px;
    font-size: 30px;
}

.hero p {
    color: #DCE8F5;
    margin-bottom: 0;
}

.panel {
    background: white;
    padding: 18px;
    border: 1px solid #E5EAF1;
    border-radius: 13px;
    margin-bottom: 15px;
}

.welcome {
    background: white;
    border: 1px solid #E5EAF1;
    border-radius: 14px;
    padding: 24px;
    margin: 15px 0;
}

.source-card {
    background: #F8FAFD;
    border: 1px solid #E3EAF2;
    border-radius: 10px;
    padding: 12px;
    margin: 10px 0;
}

.stChatMessage {
    border-radius: 12px;
}

.status-online {
    background: #E7F7EE;
    color: #16834A;
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 700;
}

.pipeline-row {
    background: #F7F9FC;
    border: 1px solid #E7ECF2;
    border-radius: 8px;
    padding: 10px;
    margin: 7px 0;
    font-size: 13px;
}

.section-label {
    color: #64748B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "messages": [],
    "latest_sources": [],
    "latest_snippets": [],
    "latest_query": "",
    "recent_questions": [],
    "mode": "Research Q&A",
    "pipeline_status": [],
    "comparison_report": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# INITIALIZE RAG
# ==================================================

@st.cache_resource(show_spinner="Loading research knowledge base...")
def initialize_rag():

    vector_store = load_vector_store()

    data = vector_store._collection.get(
        include=["documents", "metadatas"]
    )

    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    if not documents:
        raise RuntimeError("No indexed documents found in ChromaDB.")

    chunks = [
        Document(
            page_content=document,
            metadata=metadata or {},
        )
        for document, metadata in zip(documents, metadatas)
    ]

    bm25_index = build_bm25_index(chunks)
    papers = get_available_papers(chunks)

    return chunks, bm25_index, vector_store, papers


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def get_source_value(source, *keys, default="Unknown"):

    for key in keys:
        if source.get(key) is not None:
            return source[key]

    return default


def make_snippets(ranked_results):

    snippets = []

    for item in ranked_results:

        document = item[0]

        snippets.append({
            "file_name": document.metadata.get(
                "file_name", "Unknown paper"
            ),
            "page": document.metadata.get("page", "Unknown"),
            "content": document.page_content[:650],
            "rerank_score": item[1],
        })

    return snippets


def render_sources():

    sources = st.session_state.latest_sources

    if not sources:
        st.info("Sources will appear here after your first question.")
        return

    for source in sources:

        file_name = get_source_value(source, "file_name")
        page = get_source_value(source, "page")
        source_id = get_source_value(
            source, "source", "source_index"
        )

        st.markdown(
            f"""
            <div class="source-card">
                <b>📄 {file_name}</b><br>
                <span style="color:#64748B;font-size:13px;">
                    Page: {page} &nbsp; | &nbsp;
                    Source: {source_id}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    snippets = st.session_state.latest_snippets

    if snippets:

        st.markdown("#### Retrieved Text Snippets")

        for snippet in snippets:

            with st.expander(
                f"{snippet['file_name']} — Page {snippet['page']}"
            ):
                st.write(snippet["content"])


def render_pipeline():

    stages = [
        "ChromaDB Semantic Search",
        "BM25 Keyword Search",
        "Reciprocal Rank Fusion",
        "CrossEncoder Reranking",
        "Groq Answer Generation",
        "Citation Validation",
    ]

    completed = st.session_state.pipeline_status

    for stage in stages:

        if stage in completed:
            icon = "🟢"
            status = "Completed"
        else:
            icon = "⚪"
            status = "Waiting"

        st.markdown(
            f"""
            <div class="pipeline-row">
                {icon} &nbsp; <b>{stage}</b>
                <span style="float:right;color:#64748B;">
                    {status}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================================================
# INITIALIZE APPLICATION
# ==================================================

try:

    chunks, bm25_index, vector_store, papers = initialize_rag()
    rag_ready = True
    rag_error = None

except Exception as error:

    rag_ready = False
    rag_error = str(error)
    chunks, bm25_index, vector_store, papers = [], None, None, []


# ==================================================
# LEFT SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 📚 Research Copilot")
    st.caption("AI-powered research intelligence")

    st.divider()

    st.markdown(
        '<p class="section-label">WORKSPACE</p>',
        unsafe_allow_html=True,
    )

    if st.button("＋ New Conversation", use_container_width=True):

        st.session_state.messages = []
        st.session_state.latest_sources = []
        st.session_state.latest_snippets = []
        st.session_state.latest_query = ""
        st.session_state.pipeline_status = []
        st.session_state.comparison_report = None

        st.rerun()

    st.markdown("#### Select Workspace")

    selected_mode = st.radio(
        "Workspace",
        ["Research Q&A", "Paper Comparison"],
        index=0 if st.session_state.mode == "Research Q&A" else 1,
        label_visibility="collapsed",
    )

    st.session_state.mode = selected_mode

    st.divider()

    st.markdown(
        '<p class="section-label">RECENT CONVERSATIONS</p>',
        unsafe_allow_html=True,
    )

    if st.session_state.recent_questions:

        for question in reversed(
            st.session_state.recent_questions[-5:]
        ):
            st.caption("💬 " + question[:55])

    else:
        st.caption("No recent conversations yet.")

    st.divider()

    st.markdown(
        '<p class="section-label">SYSTEM STATUS</p>',
        unsafe_allow_html=True,
    )

    if rag_ready:
        st.success("● AI Engine Online")
        st.caption("ChromaDB and BM25 initialized")
    else:
        st.error("AI Engine Offline")
        st.caption(rag_error)


# ==================================================
# TOP BAR
# ==================================================

top_left, top_right = st.columns([0.75, 0.25])

with top_left:
    st.markdown("### Research Intelligence Workspace")

with top_right:
    if rag_ready:
        st.markdown(
            '<p class="status-online">● SYSTEM ONLINE</p>',
            unsafe_allow_html=True,
        )


# ==================================================
# HERO
# ==================================================

st.markdown("""
<div class="hero">
    <h1>Research Paper Assistant</h1>
    <p>
        Explore research knowledge, analyze scientific papers,
        and generate evidence-based insights with AI.
    </p>
</div>
""", unsafe_allow_html=True)


if not rag_ready:
    st.error(f"RAG initialization failed: {rag_error}")
    st.stop()


# ==================================================
# THREE COLUMN WORKSPACE
# ==================================================

left, center, right = st.columns(
    [0.02, 0.60, 0.38],
    gap="medium",
)


# ==================================================
# CENTER: AI CONVERSATION
# ==================================================

with center:

    st.markdown("### ✦ AI Conversation")

    st.caption(
        "Your research workspace for document-grounded answers."
    )

    # ----------------------------------------------
    # RESEARCH Q&A
    # ----------------------------------------------

    if st.session_state.mode == "Research Q&A":

        if not st.session_state.messages:

            st.markdown("""
            <div class="welcome">
                <h3>Welcome to Research Paper Assistant 👋</h3>
                <p>
                    Ask questions across your indexed research papers.
                    Get grounded answers with page-level citations.
                </p>
                <hr>
                <b>Try asking:</b>
                <ul>
                    <li>What is the Lost in the Middle phenomenon?</li>
                    <li>Explain the main challenges in RAG systems.</li>
                    <li>What are the limitations of current retrieval methods?</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    st.caption(
                        f"Citations: {message.get('citation_count', 0)}"
                    )

        question = st.chat_input(
            "Ask a question about your research papers..."
        )

        if question:

            st.session_state.latest_query = question
            st.session_state.recent_questions.append(question)

            st.session_state.messages.append({
                "role": "user",
                "content": question,
            })

            st.session_state.pipeline_status = []

            with st.spinner("Searching research papers..."):

                try:

                    candidates = hybrid_search(
                        question,
                        chunks,
                        bm25_index,
                        vector_store,
                        k=15,
                    )

                    st.session_state.pipeline_status = [
                        "ChromaDB Semantic Search",
                        "BM25 Keyword Search",
                        "Reciprocal Rank Fusion",
                    ]

                    ranked = rerank_documents(
                        question,
                        candidates,
                        top_n=5,
                    )

                    st.session_state.pipeline_status.append(
                        "CrossEncoder Reranking"
                    )

                    result = generate_answer(question, ranked)

                    st.session_state.pipeline_status.extend([
                        "Groq Answer Generation",
                        "Citation Validation",
                    ])

                    answer = result.get("answer", "")
                    sources = result.get("sources", [])

                    st.session_state.latest_sources = sources
                    st.session_state.latest_snippets = make_snippets(
                        ranked
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "citation_count": result.get(
                            "citation_count", 0
                        ),
                    })

                    if result.get("invalid_citations"):
                        st.warning("Invalid citations detected.")

                    st.rerun()

                except Exception as error:
                    st.error(f"Unable to generate answer: {error}")

    # ----------------------------------------------
    # PAPER COMPARISON
    # ----------------------------------------------

    else:

        st.markdown("""
        <div class="welcome">
            <h3>Research Paper Comparison</h3>
            <p>
                Compare research objectives, methodologies,
                datasets, findings and limitations across papers.
            </p>
        </div>
        """, unsafe_allow_html=True)

        selected_papers = st.multiselect(
            "Select research papers",
            papers,
            default=papers[:2] if len(papers) >= 2 else papers,
        )

        comparison_question = st.text_area(
            "Comparison Question",
            placeholder=(
                "Compare the objectives, methodologies, findings "
                "and limitations of the selected papers."
            ),
            height=100,
        )

        if st.button(
            "Generate Research Comparison",
            type="primary",
            use_container_width=True,
        ):

            if len(selected_papers) < 2:
                st.warning("Select at least two papers.")

            elif not comparison_question.strip():
                st.warning("Enter a comparison question.")

            else:

                st.session_state.latest_query = comparison_question
                st.session_state.pipeline_status = []

                with st.spinner(
                    "Analyzing and comparing research papers..."
                ):

                    try:

                        result = compare_research_papers(
                            question=comparison_question,
                            selected_papers=selected_papers,
                            chunks=chunks,
                            bm25=bm25_index,
                            vector_store=vector_store,
                        )

                        st.session_state.pipeline_status = [
                            "ChromaDB Semantic Search",
                            "BM25 Keyword Search",
                            "Reciprocal Rank Fusion",
                            "CrossEncoder Reranking",
                            "Groq Answer Generation",
                            "Citation Validation",
                        ]

                        st.session_state.latest_sources = (
                            result.get("sources", [])
                        )

                        st.session_state.latest_snippets = []
                        st.session_state.comparison_report = result

                        st.rerun()

                    except Exception as error:
                        st.error(f"Comparison failed: {error}")

        if st.session_state.comparison_report:

            report = st.session_state.comparison_report

            st.divider()
            st.markdown("### 📊 Comparison Report")
            st.markdown(report.get("answer", ""))

            st.caption(
                f"Citations: {report.get('citation_count', 0)}"
            )

            if report.get("invalid_citations"):
                st.warning("Some invalid citations were detected.")

            for paper, status in report.get(
                "paper_status", {}
            ).items():

                if status == "Evidence retrieved":
                    st.success(f"{paper}: {status}")
                else:
                    st.warning(f"{paper}: {status}")


# ==================================================
# RIGHT: KNOWLEDGE SOURCES
# ==================================================

with right:

    st.markdown("### 📚 Knowledge Sources")

    st.caption("Retrieved research evidence")

    if st.session_state.latest_query:

        st.info(
            "Latest query: "
            + st.session_state.latest_query[:150]
        )

    render_sources()

    st.divider()

    st.markdown("### ⚙ Retrieval Pipeline")

    render_pipeline()


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Research Paper Assistant | ChromaDB · BM25 · RRF · "
    "CrossEncoder · Groq"
)
