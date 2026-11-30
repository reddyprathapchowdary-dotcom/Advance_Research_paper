
import asyncio
import json

from pathlib import Path

from backend.evaluation.ragas_evaluate import (
    initialize_evaluator,
    initialize_metrics,
    evaluate_metric
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "backend"
    / "evaluation"
    / "ragas_test_data.json"
)


def main():

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    # Question 1 only
    sample = data[0]

    llm, embeddings = initialize_evaluator()

    metrics = initialize_metrics(
        llm,
        embeddings
    )

    print("\nTesting Faithfulness")
    print("Question:", sample["user_input"])

    result = asyncio.run(
        evaluate_metric(
            metric=metrics["faithfulness"],
            metric_name="faithfulness",
            sample=sample
        )
    )

    print("\nFaithfulness score:", result["score"])
    print("Reason:", result["reason"])


if __name__ == "__main__":
    main()
