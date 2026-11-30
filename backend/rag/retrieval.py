

from backend.rag.vectorstore import load_vector_store


def search_documents(
    question: str,
    vector_store=None,
    k: int = 5
):
    """
    Retrieve the most relevant research-paper chunks.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if vector_store is None:
        vector_store = load_vector_store()

    results = vector_store.similarity_search_with_score(
        query=question,
        k=k
    )

    return results


def display_results(question, results):

    print("\n" + "=" * 75)
    print("QUESTION:", question)
    print("=" * 75)

    retrieved_papers = set()

    if not results:
        print("No results found.")
        return

    for index, (document, score) in enumerate(results, start=1):

        file_name = document.metadata.get(
            "file_name", "Unknown"
        )

        page = document.metadata.get(
            "page", "Unknown"
        )

        retrieved_papers.add(file_name)

        print(f"\nResult {index}")
        print("-" * 50)
        print("Paper:", file_name)
        print("Page:", page)
        print("Distance:", round(float(score), 4))
        print("\nRetrieved content:")
        print(document.page_content[:500])

    print("\nRetrieval coverage:")
    print("Unique papers retrieved:", len(retrieved_papers))

    for paper in sorted(retrieved_papers):
        print("-", paper)


if __name__ == "__main__":

    # Load ChromaDB only once
    print("Loading ChromaDB...")

    vector_store = load_vector_store()

    print("Vector store loaded successfully.")

    # Questions grouped by research paper
    test_questions = {

        "lost_in_the_middle.pdf": [
            "How does the position of relevant information affect "
            "language model performance in long contexts?",

            "What is the lost in the middle phenomenon?",

            "How does model performance change when relevant "
            "information appears in the middle of the input context?"
        ],

        "rag_survey.pdf": [
            "What are the three stages of RAG development?",

            "What is the difference between Naive RAG, "
            "Advanced RAG and Modular RAG?",

            "What are the major challenges and limitations of RAG systems?"
        ],

        "sample.pdf": [
            "What is the difference between RAG-Sequence and RAG-Token?",

            "How does the Dense Passage Retrieval retriever work?",

            "What is the role of the generator in the RAG architecture?"
        ]
    }

    total_questions = 0

    for expected_paper, questions in test_questions.items():

        print("\n\n")
        print("#" * 75)
        print("TESTING PAPER:", expected_paper)
        print("#" * 75)

        for question in questions:

            results = search_documents(
                question=question,
                vector_store=vector_store,
                k=5
            )

            display_results(question, results)

            total_questions += 1

    print("\n\n" + "=" * 75)
    print("SEMANTIC RETRIEVAL TEST COMPLETED")
    print("=" * 75)
    print("Total questions tested:", total_questions)
    print("Expected papers tested:", len(test_questions))


