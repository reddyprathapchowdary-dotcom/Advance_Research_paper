

from pathlib import Path

from backend.evaluation.test_dataset import get_test_dataset

from backend.rag.ingestion import load_multiple_pdfs
from backend.rag.chunking import split_documents

from backend.rag.hybrid_search import (
    build_bm25_index,
    hybrid_search
)

from backend.rag.retrieval import load_vector_store
from backend.rag.reranking import rerank_documents


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"

TOP_K = 5
CANDIDATE_K = 15


def evaluate_question(item, chunks, bm25, vector_store):

    question = item["question"]
    relevant_papers = set(item["relevant_papers"])
    expected_keywords = item["expected_keywords"]

    # Step 1: Hybrid retrieval
    candidates = hybrid_search(
        question=question,
        chunks=chunks,
        bm25=bm25,
        vector_store=vector_store,
        k=CANDIDATE_K
    )

    # Step 2: Cross-Encoder reranking
    results = rerank_documents(
        question=question,
        candidates=candidates,
        top_n=TOP_K
    )

    # Step 3: Identify relevant retrieved results
    relevant_ranks = []

    for rank, result in enumerate(results, start=1):

        document = result[0]
        retrieved_paper = document.metadata.get("file_name")

        if retrieved_paper in relevant_papers:
            relevant_ranks.append(rank)

    # Hit Rate
    hit = 1 if relevant_ranks else 0

    # Reciprocal Rank
    reciprocal_rank = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0
    )

    # Paper-level Precision@K
    precision = (
        len(relevant_ranks) / TOP_K
    )

    # Keyword coverage
    retrieved_text = " ".join(
        result[0].page_content.lower()
        for result in results
    )

    matched_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in retrieved_text
    ]

    keyword_coverage = (
        len(matched_keywords) / len(expected_keywords)
        if expected_keywords
        else 0
    )

    return {
        "question": question,
        "relevant_papers": sorted(relevant_papers),
        "hit": hit,
        "reciprocal_rank": reciprocal_rank,
        "precision": precision,
        "keyword_coverage": keyword_coverage,
        "relevant_ranks": relevant_ranks,
        "results": results,
        "matched_keywords": matched_keywords
    }


def run_evaluation():

    print("\nLoading research papers...")

    documents = load_multiple_pdfs(str(PAPERS_DIR))
    chunks = split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("\nBuilding BM25 index...")
    bm25 = build_bm25_index(chunks)

    print("\nLoading ChromaDB...")
    vector_store = load_vector_store()

    dataset = get_test_dataset()

    evaluation_results = []

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION STARTED")
    print("=" * 65)

    for index, item in enumerate(dataset, start=1):

        print(f"\nEvaluating question {index}/{len(dataset)}")

        result = evaluate_question(
            item=item,
            chunks=chunks,
            bm25=bm25,
            vector_store=vector_store
        )

        evaluation_results.append(result)

        print(f"Question: {result['question']}")
        print(
            f"Relevant papers: "
            f"{', '.join(result['relevant_papers'])}"
        )

        print(
            f"Relevant paper found: "
            f"{'YES' if result['hit'] else 'NO'}"
        )

        print(f"Relevant ranks: {result['relevant_ranks']}")
        print(f"Precision@{TOP_K}: {result['precision']:.2%}")
        print(
            f"Keyword coverage: "
            f"{result['keyword_coverage']:.2%}"
        )

        print("Retrieved papers:")

        for rank, retrieved in enumerate(
            result["results"],
            start=1
        ):

            document = retrieved[0]
            rerank_score = retrieved[1]

            print(
                f"  Rank {rank}: "
                f"{document.metadata.get('file_name')} | "
                f"Page {document.metadata.get('page')} | "
                f"Score: {rerank_score:.4f}"
            )

    # Aggregate metrics
    total = len(evaluation_results)

    if total == 0:
        raise ValueError("Evaluation dataset is empty.")

    hit_rate = sum(
        result["hit"]
        for result in evaluation_results
    ) / total

    mrr = sum(
        result["reciprocal_rank"]
        for result in evaluation_results
    ) / total

    mean_precision = sum(
        result["precision"]
        for result in evaluation_results
    ) / total

    mean_keyword_coverage = sum(
        result["keyword_coverage"]
        for result in evaluation_results
    ) / total

    # Final report
    print("\n" + "=" * 65)
    print("FINAL RETRIEVAL EVALUATION REPORT")
    print("=" * 65)

    print(f"Total questions: {total}")
    print(f"Top K: {TOP_K}")

    print(f"\nHit Rate@{TOP_K}: {hit_rate:.2%}")
    print(f"MRR@{TOP_K}: {mrr:.4f}")
    print(f"Paper Precision@{TOP_K}: {mean_precision:.2%}")
    print(f"Mean Keyword Coverage: {mean_keyword_coverage:.2%}")

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    run_evaluation()
