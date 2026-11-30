


import re
import hashlib

from rank_bm25 import BM25Okapi

from backend.rag.ingestion import load_multiple_pdfs
from backend.rag.chunking import split_documents
from backend.rag.retrieval import load_vector_store


def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def get_document_id(document):

    source = document.metadata.get("source", "")
    page = document.metadata.get("page", 0)

    content_hash = hashlib.sha1(
        document.page_content.encode("utf-8")
    ).hexdigest()[:12]

    return f"{source}_{page}_{content_hash}"


def build_bm25_index(chunks):

    tokenized_chunks = [
        tokenize(chunk.page_content)
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_chunks)


def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    top_k=10,
    rrf_k=60
):

    scores = {}
    documents = {}

    # Semantic search ranking
    for rank, document in enumerate(
        semantic_results,
        start=1
    ):

        doc_id = get_document_id(document)

        scores[doc_id] = (
            scores.get(doc_id, 0)
            + 1 / (rrf_k + rank)
        )

        documents[doc_id] = document

    # Keyword search ranking
    for rank, document in enumerate(
        keyword_results,
        start=1
    ):

        doc_id = get_document_id(document)

        scores[doc_id] = (
            scores.get(doc_id, 0)
            + 1 / (rrf_k + rank)
        )

        documents[doc_id] = document

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        (documents[doc_id], scores[doc_id])
        for doc_id in ranked_ids
    ][:top_k]


def remove_duplicate_chunks(results):

    unique_results = []
    seen_content = set()

    for document, score in results:

        normalized_content = " ".join(
            document.page_content.lower().split()
        )

        if normalized_content in seen_content:
            continue

        seen_content.add(normalized_content)

        unique_results.append(
            (document, score)
        )

    return unique_results


def hybrid_search(
    question,
    chunks,
    bm25,
    vector_store,
    k=10,
    file_name=None
):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    # 1. Identify eligible chunks for BM25
    if file_name:

        eligible_indices = [
            index
            for index, chunk in enumerate(chunks)
            if chunk.metadata.get("file_name") == file_name
        ]

    else:

        eligible_indices = list(range(len(chunks)))

    # 2. Keyword retrieval using BM25
    question_tokens = tokenize(question)

    bm25_scores = bm25.get_scores(
        question_tokens
    )

    keyword_indices = sorted(
        eligible_indices,
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    keyword_indices = [
        index
        for index in keyword_indices
        if bm25_scores[index] > 0
    ][:k + 5]

    keyword_results = [
        chunks[index]
        for index in keyword_indices
    ]

    # 3. Semantic retrieval
    if file_name:

        semantic_results = vector_store.similarity_search(
            question,
            k=k + 5,
            filter={
                "file_name": file_name
            }
        )

    else:

        semantic_results = vector_store.similarity_search(
            question,
            k=k + 5
        )

    # 4. Reciprocal Rank Fusion
    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        top_k=k * 2
    )

    # 5. Remove duplicate chunks
    final_results = remove_duplicate_chunks(
        fused_results
    )

    return final_results[:k]


if __name__ == "__main__":

    print("Loading research papers...")

    documents = load_multiple_pdfs("data/papers")

    chunks = split_documents(documents)

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("\nLoading vector store...")

    vector_store = load_vector_store()

    questions = [
        "What are RAG-Sequence and RAG-Token?",
        "How does the DPR retriever work?",
        "What is the role of the generator in RAG?"
    ]

    for question in questions:

        results = hybrid_search(
            question=question,
            chunks=chunks,
            bm25=bm25,
            vector_store=vector_store,
            k=10
        )

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        print("Unique results:", len(results))

        for index, (document, score) in enumerate(
            results,
            start=1
        ):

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
                "RRF score:",
                round(score, 5)
            )

            print("\nContent:")
            print(document.page_content[:400])

