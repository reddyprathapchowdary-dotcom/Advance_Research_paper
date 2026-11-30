# Advanced Research Paper Assistant



A Multi-Document Retrieval-Augmented Generation (RAG) application that helps users search, understand, and compare information across multiple research papers.



## Overview



The Advanced Research Paper Assistant allows users to ask natural-language questions across multiple research papers. It retrieves relevant passages using hybrid search, reranks retrieved documents, and generates context-grounded answers with source citations.



## Key Features



- Multi-PDF document ingestion

- Text extraction and recursive chunking

- HuggingFace sentence embeddings

- ChromaDB vector storage

- BM25 keyword-based retrieval

- Hybrid search using Reciprocal Rank Fusion (RRF)

- Cross-Encoder reranking

- LLM-based answer generation

- Source citations with paper names and page numbers

- FastAPI backend

- Streamlit interactive frontend

- RAG evaluation using custom metrics and RAGAS



## Technology Stack



| Component | Technology |

|---|---|

| Language | Python |

| LLM Framework | LangChain |

| LLM Provider | Groq |

| Embeddings | Sentence Transformers |

| Vector Database | ChromaDB |

| Keyword Retrieval | BM25 |

| Hybrid Retrieval | Reciprocal Rank Fusion |

| Reranking | Cross-Encoder |

| Backend | FastAPI |

| Frontend | Streamlit |

| Evaluation | RAGAS |



## Architecture



1. Load research papers from PDF files.

2. Extract text and split it into overlapping chunks.

3. Generate embeddings for document chunks.

4. Store embeddings in ChromaDB.

5. Retrieve relevant passages using vector search and BM25.

6. Combine rankings using Reciprocal Rank Fusion.

7. Rerank candidates using a Cross-Encoder.

8. Generate grounded answers using an LLM.

9. Return answers with source and page citations.



## Project Structure

```text

Advance\_Research\_paper/

## Project Structure
Advance_Research_paper/
|
|-- backend/
|   |
|   |-- rag/
|   |   |-- chunking.py
|   |   |-- comparison.py
|   |   |-- embeddings.py
|   |   |-- generation.py
|   |   |-- hybrid_search.py
|   |   |-- ingestion.py
|   |   |-- reranking.py
|   |   |-- retrieval.py
|   |   |-- vectorstore.py
|   |
|   |-- evaluation/
|   |   |-- answer_evaluation.py
|   |   |-- evaluate.py
|   |   |-- prepare_ragas_data.py
|   |   |-- ragas_embeddings.py
|   |   |-- ragas_evaluate.py
|   |
|   |-- main.py
|
|-- frontend/
|   |-- app.py
|
|-- data/
|   |-- papers/
|   |-- chroma_db/
|
|-- requirements.txt
|-- .env
|-- .gitignore
|-- README.md

## Installation



### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd Advance\_Research\_paper

```



### 2. Create a virtual environment



```bash

python -m venv venv

```



Activate on Windows:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



### 3. Install dependencies



```bash

pip install -r requirements.txt

```



### 4. Configure environment variables



Create a `.env` file in the project root:



```env

GROQ\_API\_KEY=your\_groq\_api\_key

```



Never commit API keys.



### 5. Add research papers



Place your PDF files inside:



```text

data/papers/

```



### 6. Run the FastAPI backend



```bash

python -m uvicorn backend.main:app --reload

```



API documentation:



```text

http://127.0.0.1:8000/docs

```



### 7. Run the Streamlit frontend



Open another terminal:



```bash

streamlit run frontend/app.py

```



## Retrieval Evaluation



The retrieval pipeline was evaluated using a 15-question test dataset.



| Metric | Result |

|---|---:|

| Hit Rate@5 | 100% |

| MRR@5 | 0.9556 |

| Paper Precision@5 | 89.33% |

| Mean Keyword Coverage | 89% |



These are results from the project's custom paper-level retrieval evaluation.



## Future Improvements



- Complete full RAGAS evaluation.

- Improve research-paper comparison capabilities.

- Add support for additional document formats.

- Improve evaluation with passage-level ground-truth annotations.



## Security



API keys, virtual environments, local databases, research PDFs, and local evaluation datasets are excluded through `.gitignore`.



## Author



Developed as a Generative AI and Retrieval-Augmented Generation portfolio project.


