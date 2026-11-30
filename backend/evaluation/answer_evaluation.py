

import json
import re
import time
from pathlib import Path

from backend.rag.ingestion import load_multiple_pdfs
from backend.rag.chunking import split_documents

from backend.rag.hybrid_search import (
    build_bm25_index,
    hybrid_search
)

from backend.rag.retrieval import load_vector_store
from backend.rag.reranking import rerank_documents

from backend.rag.generation import (
    load_llm,
    generate_answer,
    build_context
)


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PAPERS_DIR = PROJECT_ROOT / "data" / "papers"

RESULTS_FILE = (
    PROJECT_ROOT
    / "backend"
    / "evaluation"
    / "answer_evaluation_results.json"
)

TOP_K = 5

MAX_CONTEXT_CHARS = 6000
MAX_ANSWER_CHARS = 3000

MAX_RETRIES = 3
RETRY_DELAY = 5


# --------------------------------------------------
# 2. TEST QUESTIONS
# --------------------------------------------------

TEST_CASES = [
    {
        "question": (
            "How does the DPR retriever work "
            "in the original RAG architecture?"
        )
    },
    {
        "question": (
            "What is the difference between "
            "RAG-Sequence and RAG-Token?"
        )
    },
    {
        "question": (
            "What is the lost in the middle phenomenon "
            "in long-context language models?"
        )
    }
]


# --------------------------------------------------
# 3. SAVE RESULTS
# --------------------------------------------------

def save_results(results):

    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )


# --------------------------------------------------
# 4. LLM-AS-A-JUDGE EVALUATOR
# --------------------------------------------------

def evaluate_answer(question, context, answer):

    llm = load_llm()

    # Reduce input token usage
    context = context[:MAX_CONTEXT_CHARS]

    answer = answer[:MAX_ANSWER_CHARS]

    system_prompt = """
You are an evaluator of RAG systems.

Evaluate the answer using the question and context.

Give scores from 1 to 5.

METRICS:

1. faithfulness:
Are the answer's claims supported by the context?

2. answer_relevancy:
Does the answer directly address the question?

3. context_relevancy:
Does the context contain useful information
for answering the question?

SCORING:

1 = Very poor
2 = Poor
3 = Average
4 = Good
5 = Excellent

RULES:

- Do not reward unsupported claims.
- Evaluate only the supplied information.
- Return valid JSON only.
- Do not use Markdown code fences.
- Keep the reason under 30 words.

OUTPUT FORMAT:

{
    "faithfulness": 1,
    "answer_relevancy": 1,
    "context_relevancy": 1,
    "reason": "Short explanation."
}
"""

    human_prompt = f"""
QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
{answer}

Evaluate this answer.
Return JSON only.
"""

    # Retry temporary API failures
    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = llm.invoke([
                ("system", system_prompt),
                ("human", human_prompt)
            ])

            content = response.content

            if not isinstance(content, str):
                content = str(content)

            content = content.strip()

            # Extract JSON
            json_match = re.search(
                r"\{.*\}",
                content,
                re.DOTALL
            )

            if not json_match:

                raise ValueError(
                    "Evaluator did not return valid JSON."
                )

            evaluation = json.loads(
                json_match.group()
            )

            required_metrics = [
                "faithfulness",
                "answer_relevancy",
                "context_relevancy"
            ]

            # Validate scores
            for metric in required_metrics:

                score = evaluation.get(metric)

                if (
                    not isinstance(score, (int, float))
                    or isinstance(score, bool)
                    or not 1 <= score <= 5
                ):

                    raise ValueError(
                        f"Invalid {metric} score: {score}"
                    )

            evaluation["reason"] = str(
                evaluation.get("reason", "")
            )

            return evaluation

        except Exception as error:

            error_text = str(error).lower()

            is_rate_limit = (
                "429" in error_text
                or "rate limit" in error_text
                or "rate_limit_exceeded" in error_text
            )

            if is_rate_limit and attempt < MAX_RETRIES:

                wait_time = RETRY_DELAY * attempt

                print(
                    f"\nGroq rate limit reached. "
                    f"Retrying in {wait_time} seconds "
                    f"({attempt}/{MAX_RETRIES - 1})..."
                )

                time.sleep(wait_time)

            else:

                raise RuntimeError(
                    f"Answer evaluation failed: {error}"
                ) from error


# --------------------------------------------------
# 5. RUN ANSWER EVALUATION
# --------------------------------------------------

def run_evaluation():

    print("\nLoading research papers...")

    documents = load_multiple_pdfs(
        str(PAPERS_DIR)
    )

    chunks = split_documents(documents)

    print("\nTotal chunks:", len(chunks))

    print("\nBuilding BM25 index...")

    bm25 = build_bm25_index(chunks)

    print("\nLoading vector store...")

    vector_store = load_vector_store()

    all_scores = {
        "faithfulness": [],
        "answer_relevancy": [],
        "context_relevancy": []
    }

    completed_results = []

    # --------------------------------------------------
    # Evaluate each question
    # --------------------------------------------------

    for index, test_case in enumerate(
        TEST_CASES,
        start=1
    ):

        question = test_case["question"]

        print("\n" + "=" * 70)

        print(
            f"QUESTION {index}/{len(TEST_CASES)}"
        )

        print("=" * 70)

        print("\nQuestion:", question)

        # Hybrid retrieval
        candidates = hybrid_search(
            question=question,
            chunks=chunks,
            bm25=bm25,
            vector_store=vector_store,
            k=15
        )

        # Cross-Encoder reranking
        reranked_results = rerank_documents(
            question=question,
            candidates=candidates,
            top_n=TOP_K
        )

        # Build exact context
        context, sources = build_context(
            reranked_results
        )

        # Generate answer
        result = generate_answer(
            question=question,
            reranked_results=reranked_results
        )

        answer = result["answer"]

        print("\nGenerated Answer:")
        print(answer)

        print(
            "\nValid citations:",
            result["citation_count"]
        )

        print(
            "Invalid citations:",
            result["invalid_citations"]
        )

        # Evaluate answer
        evaluation = evaluate_answer(
            question=question,
            context=context,
            answer=answer
        )

        print("\nANSWER QUALITY SCORES")

        print("-" * 40)

        for metric in all_scores:

            score = evaluation[metric]

            all_scores[metric].append(score)

            print(
                f"{metric.replace('_', ' ').title()}: "
                f"{score}/5"
            )

        print("\nEvaluator Reason:")

        print(
            evaluation.get(
                "reason",
                "Not provided"
            )
        )

        # Save completed result
        question_result = {
            "question_number": index,
            "question": question,
            "answer": answer,
            "sources": result["sources"],
            "citation_count": result["citation_count"],
            "invalid_citations": result["invalid_citations"],
            "evaluation": evaluation
        }

        completed_results.append(question_result)

        save_results(completed_results)

        print("\nResult saved successfully.")

    # --------------------------------------------------
    # 6. FINAL AGGREGATE RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 70)

    print("FINAL ANSWER EVALUATION RESULTS")

    print("=" * 70)

    for metric, scores in all_scores.items():

        average = sum(scores) / len(scores)

        print(
            f"{metric.replace('_', ' ').title()}: "
            f"{average:.2f}/5"
        )

    print(
        "\nTotal questions evaluated:",
        len(completed_results)
    )

    print("\nResults saved at:")

    print(RESULTS_FILE)

    print("\nAnswer evaluation completed successfully!")


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

if __name__ == "__main__":

    run_evaluation()
