

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings


@lru_cache(maxsize=1)
def load_embedding_model():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return embedding_model


def generate_embeddings(chunks):

    embedding_model = load_embedding_model()

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    vectors = embedding_model.embed_documents(texts)

    return vectors


if __name__ == "__main__":

    from backend.rag.ingestion import load_multiple_pdfs
    from backend.rag.chunking import split_documents

    documents = load_multiple_pdfs("data/papers")

    chunks = split_documents(documents)

    embedding_model = load_embedding_model()

    vectors = generate_embeddings(chunks)

    print("\n--------------------------------")
    print("EMBEDDING SUMMARY")
    print("--------------------------------")

    print("Total chunks:", len(chunks))
    print("Total vectors:", len(vectors))
    print("Vector dimensions:", len(vectors[0]))

    print("\nFirst vector:")
    print(vectors[0][:10])

