
import requests
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Research Paper Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://127.0.0.1:8000"
ASK_URL = f"{API_URL}/ask"
HEALTH_URL = f"{API_URL}/health"


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f8fc;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #172554, #2563eb);
        color: white;
        margin-bottom: 25px;
    }

    .source-card {
        background: white;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #e5e7eb;
        margin-bottom: 10px;
    }

    .stChatMessage {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# BACKEND HEALTH
# --------------------------------------------------

def check_backend():

    try:
        response = requests.get(
            HEALTH_URL,
            timeout=5
        )

        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        return None


# --------------------------------------------------
# ASK BACKEND
# --------------------------------------------------

def ask_question(question):

    payload = {
        "question": question,
        "top_k": 15,
        "top_n": 5,
    }

    response = requests.post(
        ASK_URL,
        json=payload,
        timeout=180,
    )

    response.raise_for_status()

    return response.json()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📚 Research Assistant")

    st.caption("AI-powered research paper analysis")

    st.divider()

    st.subheader("Backend Status")

    health = check_backend()

    if health and health.get("rag_initialized"):
        st.success("RAG System Online")
        st.metric(
            "Indexed Chunks",
            health.get("document_chunks", 0)
        )
    else:
        st.error("Backend Offline")

    st.divider()

    st.subheader("Capabilities")

    st.markdown("""
    - Multi-PDF research
    - Hybrid retrieval
    - Semantic search
    - Cross-encoder reranking
    - Citation-based answers
    - Multi-paper analysis
    """)

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Research Paper Assistant</h1>
    <p>Ask questions and explore knowledge across your research papers.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# WELCOME MESSAGE
# --------------------------------------------------

if not st.session_state.messages:

    st.markdown("### What would you like to research?")

    st.info(
        "Ask a question about the research papers indexed in the system."
    )


# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("View Sources"):

                    for source in sources:

                        st.markdown(
                            f"""
                            **{source['source']}**

                            Page: {source.get('page', 'Unknown')}  
                            Citation: Source {source.get('citation_id')}
                            """
                        )

                st.caption(
                    f"Citations: {message.get('citation_count', 0)}"
                )


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask something about your research papers..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching research papers and generating answer..."):

            try:

                result = ask_question(question)

                answer = result.get("answer", "")

                st.markdown(answer)

                sources = result.get("sources", [])

                if sources:

                    with st.expander("View Sources", expanded=True):

                        for source in sources:

                            st.markdown(
                                f"""
                                **{source['source']}**

                                Page: {source.get('page', 'Unknown')}  
                                Citation: Source {source.get('citation_id')}
                                """
                            )

                st.caption(
                    f"Citations: {result.get('citation_count', 0)}"
                )

                if result.get("invalid_citations"):
                    st.warning("Some invalid citations were detected.")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "citation_count": result.get("citation_count", 0),
                })

            except requests.exceptions.HTTPError as error:

                if error.response is not None and error.response.status_code == 429:
                    st.error("Groq rate limit reached. Please try again later.")
                else:
                    st.error(f"API error: {error}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI. "
                    "Please start the backend server."
                )

            except requests.exceptions.Timeout:
                st.error("Request timed out. Please try again.")

            except Exception as error:
                st.error(f"Unexpected error: {error}")
