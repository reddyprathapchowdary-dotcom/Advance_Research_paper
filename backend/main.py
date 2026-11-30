

from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.rag.ingestion import load_multiple_pdfs
from backend.rag.chunking import split_documents
from backend.rag.hybrid_search import (
    build_bm25_index,
    hybrid_search,
)
from backend.rag.retrieval import load_vector_store
from backend.rag.reranking import rerank_documents
from backend.rag.generation import generate_answer


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"


# --------------------------------------------------
# 2. GLOBAL RAG COMPONENTS
# --------------------------------------------------

vector_store = None
bm25_index = None
document_chunks = []


# --------------------------------------------------
# 3. REQUEST AND RESPONSE SCHEMAS
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
    )

    top_k: int = Field(default=15, ge=1, le=30)
    top_n: int = Field(default=5, ge=1, le=10)


class SourceResponse(BaseModel):
    source: str
    page: Optional[int] = None
    citation_id: Optional[int] = None


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse]
    citation_count: int
    invalid_citations: list[int]


# --------------------------------------------------
# 4. INITIALIZE RAG PIPELINE
# --------------------------------------------------

def initialize_rag_pipeline():
    global vector_store, bm25_index, document_chunks

    if not PAPERS_DIR.exists():
        raise RuntimeError(
            f"Research papers directory not found: {PAPERS_DIR}"
        )

    print("Loading research papers...")

    documents = load_multiple_pdfs(str(PAPERS_DIR))

    if not documents:
        raise RuntimeError("No research papers found.")

    print(f"Loaded pages: {len(documents)}")

    document_chunks = split_documents(documents)

    if not document_chunks:
        raise RuntimeError("No document chunks were created.")

    print(f"Created chunks: {len(document_chunks)}")

    print("Building BM25 index...")

    bm25_index = build_bm25_index(document_chunks)

    print("Loading ChromaDB vector store...")

    vector_store = load_vector_store()

    print("RAG pipeline initialized successfully.")


# --------------------------------------------------
# 5. APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_rag_pipeline()
    yield


# --------------------------------------------------
# 6. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Advanced Research Paper Assistant",
    description=(
        "A multi-document RAG application for asking "
        "questions and retrieving answers from research papers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 7. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    initialized = (
        vector_store is not None
        and bm25_index is not None
        and len(document_chunks) > 0
    )

    return {
        "status": "healthy" if initialized else "not_ready",
        "application": "Advanced Research Paper Assistant",
        "rag_initialized": initialized,
        "document_chunks": len(document_chunks),
    }


# --------------------------------------------------
# 8. ASK QUESTION
# --------------------------------------------------

@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):

    if (
        vector_store is None
        or bm25_index is None
        or not document_chunks
    ):
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not initialized.",
        )

    try:
        # Step 1: Hybrid retrieval

        retrieved_results = hybrid_search(
            question=request.question,
            chunks=document_chunks,
            bm25=bm25_index,
            vector_store=vector_store,
            k=request.top_k,
        )

        if not retrieved_results:
            raise HTTPException(
                status_code=404,
                detail="No relevant research content found.",
            )

        # Step 2: Cross-encoder reranking

        reranked_results = rerank_documents(
            question=request.question,
            candidates=retrieved_results,
            top_n=request.top_n,
        )

        if not reranked_results:
            raise HTTPException(
                status_code=404,
                detail="No relevant documents found after reranking.",
            )

        # Step 3: Generate answer and validate citations

        result = generate_answer(
            question=request.question,
            reranked_results=reranked_results,
        )

        # Step 4: Use validated source metadata

        sources = [
                     SourceResponse(
                    source=source.get("file_name", "Unknown"),
                    page=source.get("page"),
                    citation_id=source.get("source"),
    )
    for source in result.get("sources", [])
]

        return QuestionResponse(
            question=request.question,
            answer=result.get("answer", ""),
            sources=sources,
            citation_count=result.get("citation_count", 0),
            invalid_citations=result.get("invalid_citations", []),
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Question processing failed: {str(error)}",
        ) from error

