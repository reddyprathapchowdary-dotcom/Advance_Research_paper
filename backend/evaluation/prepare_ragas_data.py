
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from backend.evaluation.test_dataset import get_test_dataset
from backend.rag.ingestion import load_multiple_pdfs
from backend.rag.chunking import split_documents
from backend.rag.hybrid_search import build_bm25_index, hybrid_search
from backend.rag.retrieval import load_vector_store
from backend.rag.reranking import rerank_documents
from backend.rag.generation import generate_answer, build_context


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "backend"
    / "evaluation"
    / "ragas_test_data_full.json"
)

PAPERS_PATH = PROJECT_ROOT / "data" / "papers"

SELECTED_QUESTION_INDICES = list(range(15))

RETRIEVAL_K = 15
RERANK_TOP_N = 5

MAX_GENERATION_RETRIES = 4
RETRY_DELAYS = [5, 10, 20, 30]


# --------------------------------------------------
# 2. LOAD AND SAVE EVALUATION DATA
# --------------------------------------------------

def load_existing_evaluation_data():

    if not OUTPUT_PATH.exists():
        print("\nNo previous evaluation data found.")
        return []

    with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Existing evaluation JSON must contain a list.")

    print("\nExisting evaluation records:", len(data))

    return data


def save_evaluation_data(data):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEvaluation data saved:")
    print(OUTPUT_PATH)


# --------------------------------------------------
# 3. PREPARE RAG PIPELINE
# --------------------------------------------------

def prepare_rag_pipeline():

    print("\nLoading research papers...")

    documents = load_multiple_pdfs(str(PAPERS_PATH))

    chunks = split_documents(documents)

    print("Total pages:", len(documents))
    print("Total chunks:", len(chunks))

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("\nLoading ChromaDB...")

    vector_store = load_vector_store()

    return chunks, bm25, vector_store


# --------------------------------------------------
# 4. GENERATE ANSWER WITH RATE-LIMIT RETRIES
# --------------------------------------------------

def generate_answer_with_retry(question, reranked_results):

    for attempt in range(MAX_GENERATION_RETRIES):

        try:
            return generate_answer(
                question=question,
                reranked_results=reranked_results
            )

        except Exception as error:

            error_message = str(error).lower()

            is_rate_limit = (
                "429" in error_message
                or "rate_limit" in error_message
                or "rate limit" in error_message
                or "tokens per minute" in error_message
            )

            if not is_rate_limit:
                raise

            if attempt == MAX_GENERATION_RETRIES - 1:
                print("\nMaximum retry attempts reached.")
                raise

            wait_time = RETRY_DELAYS[attempt]

            print(
                f"\nGroq rate limit detected. "
                f"Retry {attempt + 1}/{MAX_GENERATION_RETRIES - 1} "
                f"after {wait_time} seconds."
            )

            time.sleep(wait_time)

    raise RuntimeError("Answer generation failed after retries.")


# --------------------------------------------------
# 5. PREPARE ONE EVALUATION SAMPLE
# --------------------------------------------------

def prepare_one_sample(
    question_data,
    question_id,
    chunks,
    bm25,
    vector_store
):

    question = question_data["question"]

    print("\n" + "=" * 70)
    print("QUESTION ID:", question_id)
    print("QUESTION:", question)
    print("=" * 70)

    # Step 1: Hybrid retrieval

    candidates = hybrid_search(
        question=question,
        chunks=chunks,
        bm25=bm25,
        vector_store=vector_store,
        k=RETRIEVAL_K
    )

    print("Hybrid candidates:", len(candidates))

    # Step 2: Cross-Encoder reranking

    reranked_results = rerank_documents(
        question=question,
        candidates=candidates,
        top_n=RERANK_TOP_N
    )

    print("Reranked results:", len(reranked_results))

    if not reranked_results:
        raise ValueError(
            f"No documents retrieved for question {question_id}"
        )

    # Step 3: Preserve retrieved contexts and metadata

    retrieved_contexts = []
    retrieved_metadata = []

    for rank, (
        document,
        cross_score,
        retrieval_score
    ) in enumerate(reranked_results, start=1):

        retrieved_contexts.append(document.page_content)

        retrieved_metadata.append({
            "rank": rank,
            "file_name": document.metadata.get("file_name"),
            "page": document.metadata.get("page"),
            "cross_encoder_score": cross_score,
            "rrf_score": retrieval_score
        })

    # Step 4: Get complete source mapping

    _, all_sources = build_context(reranked_results)

    # Step 5: Generate answer with retry support

    answer_result = generate_answer_with_retry(
        question,
        reranked_results
    )

    response = answer_result["answer"]

    # Step 6: Prepare RAGAS sample

    sample = {
        "user_input": question,
        "response": response,
        "retrieved_contexts": retrieved_contexts,
        "reference": question_data["ground_truth"],

        "metadata": {
            "question_id": question_id,
            "relevant_papers": question_data["relevant_papers"],
            "expected_keywords": question_data["expected_keywords"],
            "retrieved_documents": retrieved_metadata,
            "all_retrieved_sources": all_sources,
            "cited_sources": answer_result.get("sources", []),
            "citation_count": answer_result.get("citation_count", 0),
            "invalid_citations": answer_result.get(
                "invalid_citations", []
            )
        }
    }

    print("\nAnswer generated successfully.")
    print("Retrieved contexts:", len(retrieved_contexts))
    print("Citation count:", sample["metadata"]["citation_count"])

    return sample


# --------------------------------------------------
# 6. MAIN - RESUMABLE EXECUTION
# --------------------------------------------------

def main():

    load_dotenv(PROJECT_ROOT / ".env")

    print("=" * 70)
    print("RESUMABLE RAGAS EVALUATION DATA PREPARATION")
    print("=" * 70)

    dataset = get_test_dataset()

    evaluation_data = load_existing_evaluation_data()

    # Identify already completed question IDs.

    completed_ids = {
        item["metadata"]["question_id"]
        for item in evaluation_data
        if isinstance(item, dict)
        and isinstance(item.get("metadata"), dict)
        and "question_id" in item["metadata"]
    }

    print("Completed question IDs:", sorted(completed_ids))

    pending_indices = [
        index
        for index in SELECTED_QUESTION_INDICES
        if index < len(dataset)
        and (index + 1) not in completed_ids
    ]

    print("Questions remaining:", len(pending_indices))

    if not pending_indices:
        print("\nAll selected questions are already prepared.")
        return

    # Initialize RAG pipeline only when work remains.

    chunks, bm25, vector_store = prepare_rag_pipeline()

    for index in pending_indices:

        if index >= len(dataset):
            raise IndexError(
                f"Question index {index} does not exist."
            )

        question_data = dataset[index]
        question_id = index + 1

        try:

            sample = prepare_one_sample(
                question_data=question_data,
                question_id=question_id,
                chunks=chunks,
                bm25=bm25,
                vector_store=vector_store
            )

            evaluation_data.append(sample)

            # Save after every successful question.

            save_evaluation_data(evaluation_data)

            completed_ids.add(question_id)

        except Exception as error:

            print("\nQuestion preparation failed.")
            print("Question ID:", question_id)
            print("Error:", error)

            print(
                "\nPreviously completed questions remain saved."
            )

            raise

    print("\n" + "=" * 70)
    print("DATA PREPARATION COMPLETED")
    print("=" * 70)

    print("Total evaluation questions:", len(evaluation_data))

    print(
        "Total retrieved contexts:",
        sum(
            len(item["retrieved_contexts"])
            for item in evaluation_data
        )
    )


if __name__ == "__main__":
    main()
