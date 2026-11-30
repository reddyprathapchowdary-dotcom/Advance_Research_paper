

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
import instructor

from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# --------------------------------------------------
# 2. CREATE GROQ OPENAI-COMPATIBLE CLIENT
# --------------------------------------------------

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)


# --------------------------------------------------
# 3. INITIALIZE RAGAS EVALUATION LLM
# --------------------------------------------------

evaluator_llm = llm_factory(
    model="openai/gpt-oss-120b",
    provider="openai",
    client=client,
    mode=instructor.Mode.MD_JSON
)

print("RAGAS evaluator initialized successfully!")


# --------------------------------------------------
# 4. INITIALIZE FAITHFULNESS METRIC
# --------------------------------------------------

faithfulness = Faithfulness(llm=evaluator_llm)


# --------------------------------------------------
# 5. RUN SAMPLE EVALUATION
# --------------------------------------------------

result = faithfulness.score(
    user_input="What is DPR?",
    response=(
        "Dense Passage Retrieval uses separate query and "
        "passage encoders to retrieve relevant documents."
    ),
    retrieved_contexts=[
        (
            "DPR is a dense retrieval method that uses a "
            "bi-encoder architecture with separate query "
            "and passage encoders."
        )
    ]
)


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\n------------------------------")
print("RAGAS CONNECTION TEST")
print("------------------------------")

print("Faithfulness score:", result.value)
print("Reason:", result.reason)

print("\nRAGAS evaluation test completed!")

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
import instructor

from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# --------------------------------------------------
# 2. CREATE GROQ OPENAI-COMPATIBLE CLIENT
# --------------------------------------------------

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)


# --------------------------------------------------
# 3. INITIALIZE RAGAS EVALUATION LLM
# --------------------------------------------------

evaluator_llm = llm_factory(
    model="openai/gpt-oss-120b",
    provider="openai",
    client=client,
    mode=instructor.Mode.MD_JSON
)

print("RAGAS evaluator initialized successfully!")


# --------------------------------------------------
# 4. INITIALIZE FAITHFULNESS METRIC
# --------------------------------------------------

faithfulness = Faithfulness(llm=evaluator_llm)


# --------------------------------------------------
# 5. RUN SAMPLE EVALUATION
# --------------------------------------------------

result = faithfulness.score(
    user_input="What is DPR?",
    response=(
        "Dense Passage Retrieval uses separate query and "
        "passage encoders to retrieve relevant documents."
    ),
    retrieved_contexts=[
        (
            "DPR is a dense retrieval method that uses a "
            "bi-encoder architecture with separate query "
            "and passage encoders."
        )
    ]
)


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\n------------------------------")
print("RAGAS CONNECTION TEST")
print("------------------------------")

print("Faithfulness score:", result.value)
print("Reason:", result.reason)

print("\nRAGAS evaluation test completed!")

