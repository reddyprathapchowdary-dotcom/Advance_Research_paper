
import asyncio
import json
import os
import time
from pathlib import Path

import instructor
from dotenv import load_dotenv
from openai import OpenAI

from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

from backend.evaluation.ragas_embeddings import (
    RagasSentenceTransformerEmbeddings
)


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "backend"
    / "evaluation"
    / "ragas_test_data_full.json"
)

# Separate Gemini results file.
# Original Groq results remain untouched.

OUTPUT_PATH = (
    PROJECT_ROOT
    / "backend"
    / "evaluation"
    / "ragas_evaluation_results_gemini.json"
)

METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall"
]

MAX_RETRIES = 3

RETRY_DELAYS = [15, 30, 60]

REQUEST_DELAY = 3


# --------------------------------------------------
# 2. CUSTOM DAILY QUOTA EXCEPTION
# --------------------------------------------------

class DailyQuotaExceeded(Exception):
    """Raised when the API daily token quota is exhausted."""

    pass


# --------------------------------------------------
# 3. ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError(
        "GOOGLE_API_KEY not found in .env file."
    )


# --------------------------------------------------
# 4. INITIALIZE EVALUATOR
# --------------------------------------------------

def initialize_evaluator():

    client = OpenAI(
        api_key=api_key,
        base_url=(
            "https://generativelanguage.googleapis.com/"
            "v1beta/openai/"
        ),
        timeout=90.0,
        max_retries=0
    )

    evaluator_llm = llm_factory(
        model="gemini-3.8-flash",
        provider="openai",
        client=client,
        mode=instructor.Mode.MD_JSON,
        max_tokens=4096,
        temperature=0
    )

    embeddings = RagasSentenceTransformerEmbeddings()

    print("Gemini RAGAS evaluator initialized.")
    print("RAGAS embeddings initialized.")

    return evaluator_llm, embeddings


# --------------------------------------------------
# 5. INITIALIZE METRICS
# --------------------------------------------------

def initialize_metrics(llm, embeddings):

    return {
        "faithfulness": Faithfulness(llm),

        "answer_relevancy": AnswerRelevancy(
            llm,
            embeddings
        ),

        "context_precision": ContextPrecision(llm),

        "context_recall": ContextRecall(llm)
    }


# --------------------------------------------------
# 6. LOAD TEST DATA
# --------------------------------------------------

def load_test_data():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"Evaluation dataset not found: {INPUT_PATH}"
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as file:

        data = json.load(file)

    if not isinstance(data, list) or not data:

        raise ValueError(
            "Evaluation dataset is empty or invalid."
        )

    question_ids = [
        item.get("metadata", {}).get("question_id")
        for item in data
    ]

    if None in question_ids:

        raise ValueError(
            "A question is missing its question_id."
        )

    if len(question_ids) != len(set(question_ids)):

        raise ValueError(
            "Duplicate question IDs found in dataset."
        )

    print("Loaded evaluation records:", len(data))

    print("Question IDs:", question_ids)

    return data


# --------------------------------------------------
# 7. LOAD PREVIOUS RESULTS
# --------------------------------------------------

def load_previous_results():

    if not OUTPUT_PATH.exists():

        print(
            "\nNo previous Gemini evaluation results found."
        )

        return []

    with open(OUTPUT_PATH, "r", encoding="utf-8") as file:

        results = json.load(file)

    if not isinstance(results, list):

        raise ValueError(
            "Previous results file must contain a list."
        )

    print(
        "\nPrevious evaluation records:",
        len(results)
    )

    return results


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

def save_results(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = OUTPUT_PATH.with_name(
        OUTPUT_PATH.name + ".tmp"
    )

    with open(temp_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    os.replace(
        temp_path,
        OUTPUT_PATH
    )

    print(
        "Results saved:",
        OUTPUT_PATH
    )


# --------------------------------------------------
# 9. CHECK WHETHER A SCORE EXISTS
# --------------------------------------------------

def has_valid_score(question_result, metric_name):

    score = question_result.get(
        "scores", {}
    ).get(metric_name)

    return (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
    )


# --------------------------------------------------
# 10. EVALUATE ONE METRIC
# --------------------------------------------------

async def evaluate_metric(metric, metric_name, sample):

    if metric_name == "faithfulness":

        result = await metric.ascore(
            user_input=sample["user_input"],
            response=sample["response"],
            retrieved_contexts=sample["retrieved_contexts"]
        )

    elif metric_name == "answer_relevancy":

        result = await metric.ascore(
            user_input=sample["user_input"],
            response=sample["response"]
        )

    elif metric_name == "context_precision":

        result = await metric.ascore(
            user_input=sample["user_input"],
            reference=sample["reference"],
            retrieved_contexts=sample["retrieved_contexts"]
        )

    elif metric_name == "context_recall":

        result = await metric.ascore(
            user_input=sample["user_input"],
            retrieved_contexts=sample["retrieved_contexts"],
            reference=sample["reference"]
        )

    else:

        raise ValueError(
            f"Unknown metric: {metric_name}"
        )

    return getattr(
        result,
        "value",
        None
    )


# --------------------------------------------------
# 11. DETECT DAILY QUOTA ERRORS
# --------------------------------------------------

def is_daily_quota_error(error):

    message = str(error).lower()

    daily_limit_terms = [
        "tokens per day",
        "token per day",
        "daily token",
        "daily quota",
        "tpd",
        "tokens_per_day"
    ]

    return any(
        term in message
        for term in daily_limit_terms
    )


# --------------------------------------------------
# 12. DETECT RETRYABLE API ERRORS
# --------------------------------------------------

def is_retryable_rate_limit(error):

    message = str(error).lower()

    # Daily quota errors must not be retried.
    if is_daily_quota_error(error):

        return False

    retryable_terms = [

        # Rate limits
        "429",
        "rate_limit",
        "rate limit",
        "tokens per minute",
        "tpm",

        # Temporary server errors
        "500",
        "502",
        "503",
        "504",

        # Gemini availability errors
        "unavailable",
        "high demand",
        "overloaded",
        "temporarily unavailable",
        "service unavailable",

        # Network and timeout errors
        "timeout",
        "timed out",
        "connection error",
        "connection reset"
    ]

    return any(
        term in message
        for term in retryable_terms
    )


# --------------------------------------------------
# 13. EVALUATE WITH RETRIES
# --------------------------------------------------

def evaluate_metric_with_retry(
    metric,
    metric_name,
    sample
):

    for attempt in range(MAX_RETRIES + 1):

        try:

            print(
                f"\nAPI attempt: "
                f"{attempt + 1}/{MAX_RETRIES + 1}"
            )

            score = asyncio.run(
                evaluate_metric(
                    metric,
                    metric_name,
                    sample
                )
            )

            if not isinstance(score, (int, float)):

                raise ValueError(
                    "Metric returned no numeric score."
                )

            if isinstance(score, bool):

                raise ValueError(
                    "Metric returned an invalid boolean score."
                )

            return float(score)

        except Exception as error:

            # Stop immediately if daily quota is exhausted.
            if is_daily_quota_error(error):

                raise DailyQuotaExceeded(
                    str(error)
                ) from error

            # Retry temporary API failures.
            if is_retryable_rate_limit(error):

                if attempt == MAX_RETRIES:

                    print(
                        "\nMaximum retry attempts reached."
                    )

                    raise

                wait_time = RETRY_DELAYS[attempt]

                print(
                    "\nTemporary API error detected."
                    f"\nError: {type(error).__name__}"
                    f"\nDetails: {error}"
                    f"\nRetry attempt: "
                    f"{attempt + 1}/{MAX_RETRIES}"
                    f"\nWaiting {wait_time} seconds..."
                )

                time.sleep(wait_time)

                continue

            # Non-retryable errors go to run_evaluation.
            raise

    raise RuntimeError(
        "Metric evaluation failed."
    )


# --------------------------------------------------
# 14. BUILD RESULTS IN DATASET ORDER
# --------------------------------------------------

def build_ordered_results(data, previous_by_id):

    return [
        previous_by_id[
            sample["metadata"]["question_id"]
        ]
        for sample in data
        if sample["metadata"]["question_id"] in previous_by_id
    ]


# --------------------------------------------------
# 15. RESUMABLE EVALUATION
# --------------------------------------------------

def run_evaluation(
    data,
    metrics,
    previous_results
):

    previous_by_id = {}

    for item in previous_results:

        question_id = item.get("question_id")

        if question_id is not None:

            previous_by_id[question_id] = item

    for index, sample in enumerate(data, start=1):

        question_id = sample["metadata"]["question_id"]

        question_result = previous_by_id.get(
            question_id,
            {
                "question_id": question_id,
                "user_input": sample["user_input"],
                "scores": {},
                "errors": {}
            }
        )

        question_result.setdefault(
            "scores",
            {}
        )

        question_result.setdefault(
            "errors",
            {}
        )

        previous_by_id[question_id] = question_result

        print("\n" + "=" * 70)

        print(
            f"QUESTION: {question_id} "
            f"({index}/{len(data)})"
        )

        print("=" * 70)

        for metric_name, metric in metrics.items():

            # Skip previously completed metrics.
            if has_valid_score(
                question_result,
                metric_name
            ):

                print(
                    f"\nSkipping {metric_name}: "
                    f"already completed with score "
                    f"{question_result['scores'][metric_name]:.4f}"
                )

                continue

            print(
                "\nEvaluating:",
                metric_name
            )

            try:

                score = evaluate_metric_with_retry(
                    metric,
                    metric_name,
                    sample
                )

                question_result["scores"][metric_name] = score

                question_result["errors"].pop(
                    metric_name,
                    None
                )

                print(
                    "Score:",
                    score
                )

            except DailyQuotaExceeded as error:

                question_result["scores"][metric_name] = None

                question_result["errors"][metric_name] = (
                    f"DailyQuotaExceeded: {error}"
                )

                print("\n" + "!" * 70)

                print(
                    "DAILY API QUOTA EXCEEDED"
                )

                print(
                    "Stopping evaluation immediately."
                )

                print("!" * 70)

                save_results(
                    build_ordered_results(
                        data,
                        previous_by_id
                    )
                )

                print(
                    f"\nEvaluation stopped at Question "
                    f"{question_id}, Metric: {metric_name}"
                )

                print(
                    "Completed scores will be skipped "
                    "when evaluation resumes."
                )

                return build_ordered_results(
                    data,
                    previous_by_id
                )

            except Exception as error:

                question_result["scores"][metric_name] = None

                question_result["errors"][metric_name] = (
                    f"{type(error).__name__}: {error}"
                )

                print(
                    "\nEvaluation failed:",
                    type(error).__name__,
                    str(error)
                )

            # Save after every metric attempt.
            save_results(
                build_ordered_results(
                    data,
                    previous_by_id
                )
            )

            time.sleep(REQUEST_DELAY)

    return build_ordered_results(
        data,
        previous_by_id
    )


# --------------------------------------------------
# 16. PRINT SUMMARY
# --------------------------------------------------

def print_summary(results):

    print("\n" + "=" * 70)

    print(
        "FULL RAGAS EVALUATION SUMMARY"
    )

    print("=" * 70)

    print(
        "Total questions:",
        len(results)
    )

    print(
        "Total metrics:",
        len(METRIC_NAMES)
    )

    print(
        "Expected total scores:",
        len(results) * len(METRIC_NAMES)
    )

    for metric_name in METRIC_NAMES:

        scores = [
            item.get("scores", {}).get(metric_name)
            for item in results
            if has_valid_score(
                item,
                metric_name
            )
        ]

        failed = len(results) - len(scores)

        if scores:

            average = sum(scores) / len(scores)

            print(
                f"\n{metric_name}:"
                f"\n  Average: {average:.4f}"
                f"\n  Successful: {len(scores)}/{len(results)}"
                f"\n  Pending/failed: {failed}"
            )

        else:

            print(
                f"\n{metric_name}:"
                "\n  No successful scores"
            )

    completed_scores = sum(
        sum(
            1
            for metric_name in METRIC_NAMES
            if has_valid_score(
                item,
                metric_name
            )
        )
        for item in results
    )

    total_scores = (
        len(results) * len(METRIC_NAMES)
    )

    print("\n" + "-" * 70)

    print(
        f"Completed metric scores: "
        f"{completed_scores}/{total_scores}"
    )

    print(
        "\nEvaluation summary completed."
    )


# --------------------------------------------------
# 17. MAIN
# --------------------------------------------------

def main():

    print("=" * 70)

    print(
        "ADVANCED RESEARCH PAPER ASSISTANT"
    )

    print(
        "FULL RESUMABLE RAGAS EVALUATION"
    )

    print(
        "EVALUATOR: GEMINI"
    )

    print("=" * 70)

    data = load_test_data()

    previous_results = load_previous_results()

    llm, embeddings = initialize_evaluator()

    metrics = initialize_metrics(
        llm,
        embeddings
    )

    results = run_evaluation(
        data,
        metrics,
        previous_results
    )

    print_summary(results)


if __name__ == "__main__":

    main()





