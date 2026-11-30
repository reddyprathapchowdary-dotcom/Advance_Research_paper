

from functools import lru_cache

from sentence_transformers import CrossEncoder

from backend.rag.ingestion import load_multiple_pdfs
from backend.rag.chunking import split_documents
from backend.rag.hybrid_search import (
    build_bm25_index,
    hybrid_search
)
from backend.rag.retrieval import load_vector_store


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def load_reranker():

    model = CrossEncoder(
        MODEL_NAME,
        max_length=512
    )

    return model


def rerank_documents(
    question,
    candidates,
    top_n=5
):

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero")

    if not candidates:
        return []

    model = load_reranker()

    # Extract documents
    documents = [
        document
        for document, _ in candidates
    ]

    # Prepare question-document pairs
    pairs = [
        (question, document.page_content)
        for document in documents
    ]

    # Calculate Cross-Encoder relevance scores
    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    # Preserve both retrieval and reranking scores
    ranked_results = []

    for (document, retrieval_score), rerank_score in zip(
        candidates,
        scores
    ):

        ranked_results.append(
            (
                document,
                float(rerank_score),
                float(retrieval_score)
            )
        )

    # Higher Cross-Encoder score = higher relevance
    ranked_results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_results[:top_n]


if __name__ == "__main__":

    print("Loading research papers...")

    documents = load_multiple_pdfs("data/papers")

    chunks = split_documents(documents)

    print("Total pages:", len(documents))
    print("Total chunks:", len(chunks))

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("\nLoading vector store...")

    vector_store = load_vector_store()

    questions = [
        "In the original RAG architecture, how does the BART generator use documents retrieved by DPR to generate answers?"
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("=" * 70)

        # Step 1: Hybrid retrieval
        candidates = hybrid_search(
            question=question,
            chunks=chunks,
            bm25=bm25,
            vector_store=vector_store,
            k=15
        )

        print("\nHybrid candidates:", len(candidates))

        # Step 2: Cross-Encoder reranking
        results = rerank_documents(
            question=question,
            candidates=candidates,
            top_n=5
        )

        print("\nRERANKED RESULTS")

        for index, (
            document,
            cross_score,
            retrieval_score
        ) in enumerate(results, start=1):

            print(f"\nResult {index}")

            print(
                "File:",
                document.metadata.get("file_name")
            )

            print(
                "Page:",
                document.metadata.get("page")
            )

            print(
                "Cross-Encoder score:",
                round(cross_score, 4)
            )

            print(
                "RRF score:",
                round(retrieval_score, 5)
            )

            print("\nContent:")
            print(document.page_content[:700])

