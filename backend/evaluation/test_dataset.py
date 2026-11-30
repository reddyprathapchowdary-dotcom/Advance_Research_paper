

TEST_DATASET = [
    # Original RAG paper
    {
        "question": "How does the DPR retriever work in the original RAG architecture?",
        "ground_truth": "DPR uses separate question and passage encoders based on BERT. It represents questions and documents as dense vectors and retrieves relevant passages using similarity scores.",
        "relevant_papers": ["sample.pdf"],
        "expected_keywords": ["DPR", "BERT", "question encoder", "passage encoder", "dense"]
    },
    {
        "question": "What is the difference between RAG-Sequence and RAG-Token?",
        "ground_truth": "RAG-Sequence uses one retrieved document to generate the complete output sequence, while RAG-Token can use different retrieved documents when generating individual tokens.",
        "relevant_papers": ["sample.pdf"],
        "expected_keywords": ["RAG-Sequence", "RAG-Token", "document", "tokens"]
    },
    {
        "question": "What is the role of the BART generator in the original RAG architecture?",
        "ground_truth": "The BART generator combines the input question with information from retrieved documents to generate a relevant output.",
        "relevant_papers": ["sample.pdf"],
        "expected_keywords": ["BART", "generator", "retrieved documents", "input"]
    },
    {
        "question": "How does the original RAG model retrieve relevant documents?",
        "ground_truth": "The model uses a dense passage retriever to represent questions and passages as vectors and retrieve relevant passages based on their similarity.",
        "relevant_papers": ["sample.pdf"],
        "expected_keywords": ["dense passage retriever", "vectors", "similarity", "passages"]
    },
    {
        "question": "What are the main advantages of combining retrieval with generation?",
        "ground_truth": "Combining retrieval with generation allows a language model to use external knowledge, access non-parametric memory, and produce answers informed by retrieved documents.",
        "relevant_papers": ["sample.pdf", "rag_survey.pdf"],
        "expected_keywords": ["retrieval", "generation", "external knowledge", "non-parametric memory"]
    },

    # RAG Survey paper
    {
        "question": "What are the three stages of RAG development?",
        "ground_truth": "RAG development is commonly categorized into Naive RAG, Advanced RAG, and Modular RAG.",
        "relevant_papers": ["rag_survey.pdf"],
        "expected_keywords": ["Naive RAG", "Advanced RAG", "Modular RAG"]
    },
    {
        "question": "What is the difference between Naive RAG, Advanced RAG, and Modular RAG?",
        "ground_truth": "Naive RAG follows a basic retrieval and generation pipeline. Advanced RAG improves retrieval and processing techniques. Modular RAG uses flexible and interchangeable components to support more complex workflows.",
        "relevant_papers": ["rag_survey.pdf"],
        "expected_keywords": ["Naive RAG", "Advanced RAG", "Modular RAG", "retrieval", "modular"]
    },
    {
        "question": "What are the major challenges and limitations of RAG systems?",
        "ground_truth": "RAG systems can face retrieval failures, irrelevant or noisy context, knowledge conflicts, and generation errors.",
        "relevant_papers": ["rag_survey.pdf"],
        "expected_keywords": ["retrieval", "noise", "knowledge conflicts", "generation"]
    },
    {
        "question": "What are the three main components or stages of a basic RAG pipeline?",
        "ground_truth": "A basic RAG pipeline consists of retrieval, augmentation, and generation.",
        "relevant_papers": ["rag_survey.pdf"],
        "expected_keywords": ["retrieval", "augmentation", "generation"]
    },
    {
        "question": "Why is retrieval quality important in a RAG system?",
        "ground_truth": "Retrieval quality determines whether the generator receives relevant and useful context. Poor retrieval can lead to inaccurate or irrelevant answers.",
        "relevant_papers": ["rag_survey.pdf"],
        "expected_keywords": ["retrieval quality", "relevant", "context", "generator"]
    },

    # Lost in the Middle paper
    {
        "question": "What is the lost in the middle phenomenon?",
        "ground_truth": "The lost in the middle phenomenon describes how language models can perform worse when relevant information appears in the middle of a long input context compared with information placed near the beginning or end.",
        "relevant_papers": ["lost_in_the_middle.pdf"],
        "expected_keywords": ["lost in the middle", "middle", "context", "language models"]
    },
    {
        "question": "How does the position of relevant information affect language model performance?",
        "ground_truth": "Language models often use relevant information more effectively when it appears at the beginning or end of the context, while performance can decline when it appears in the middle.",
        "relevant_papers": ["lost_in_the_middle.pdf"],
        "expected_keywords": ["position", "beginning", "middle", "end", "performance"]
    },
    {
        "question": "Do language models always use information from long contexts equally well?",
        "ground_truth": "No. Language models can show position-dependent performance and may fail to use relevant information placed in the middle of long contexts.",
        "relevant_papers": ["lost_in_the_middle.pdf"],
        "expected_keywords": ["long contexts", "position", "middle", "relevant information"]
    },
    {
        "question": "What happens when relevant information is placed at the beginning or end of a long context?",
        "ground_truth": "Models generally perform better when relevant information is placed near the beginning or end than when it is placed in the middle.",
        "relevant_papers": ["lost_in_the_middle.pdf"],
        "expected_keywords": ["beginning", "end", "middle", "relevant information"]
    },
    {
        "question": "How does the lost in the middle study demonstrate position-dependent performance in long-context language models?",
        "ground_truth": "The study shows that language models do not use all context positions equally. Performance is often stronger when relevant information is near the beginning or end and weaker when it appears in the middle.",
        "relevant_papers": ["lost_in_the_middle.pdf"],
        "expected_keywords": ["position", "beginning", "middle", "end", "long context"]
    }
]


def get_test_dataset():
    """Return the complete RAG evaluation dataset."""
    return TEST_DATASET


if __name__ == "__main__":
    dataset = get_test_dataset()

    print("=" * 55)
    print("RAG EVALUATION DATASET")
    print("=" * 55)

    print(f"Total questions: {len(dataset)}")

    for index, item in enumerate(dataset, start=1):
        print(f"\n{index}. {item['question']}")
        print(f"Relevant papers: {', '.join(item['relevant_papers'])}")

    print("\nDataset loaded successfully!")
