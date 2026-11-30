
import hashlib
import json

from pathlib import Path

from langchain_chroma import Chroma

from backend.rag.ingestion import load_multiple_pdfs
from backend.rag.chunking import split_documents
from backend.rag.embeddings import load_embedding_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_DB_PATH = PROJECT_ROOT / "data" / "chroma_db"

COLLECTION_NAME = "research_papers"


def generate_document_id(source):
    """
    Generate a stable ID for each PDF.
    """
    normalized_source = str(Path(source).resolve()).lower()

    return hashlib.sha256(
        normalized_source.encode("utf-8")
    ).hexdigest()


def generate_chunk_id(document_id, page, content):
    """
    Generate a stable ID for each chunk.
    """
    content_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    unique_value = (
        f"{document_id}_{page}_{content_hash}"
    )

    return hashlib.sha256(
        unique_value.encode("utf-8")
    ).hexdigest()


def prepare_chunks(chunks):
    """
    Add document IDs and stable chunk IDs.
    """
    prepared_chunks = []
    chunk_ids = []

    for chunk in chunks:

        source = chunk.metadata.get("source", "")

        page = chunk.metadata.get("page", 0)

        document_id = generate_document_id(source)

        chunk_id = generate_chunk_id(
            document_id,
            page,
            chunk.page_content
        )

        metadata = dict(chunk.metadata)

        metadata["document_id"] = document_id
        metadata["chunk_id"] = chunk_id

        chunk.metadata = metadata

        prepared_chunks.append(chunk)

        chunk_ids.append(chunk_id)

    return prepared_chunks, chunk_ids


def load_vector_store():

    embedding_model = load_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DB_PATH)
    )

    return vector_store


def create_vector_store(chunks):

    if not chunks:
        raise ValueError("No chunks provided for indexing")

    vector_store = load_vector_store()

    prepared_chunks, chunk_ids = prepare_chunks(chunks)

    # Check which chunks already exist
    existing_records = vector_store.get(
        ids=chunk_ids,
        include=[]
    )

    existing_ids = set(
        existing_records.get("ids", [])
    )

    new_documents = []
    new_ids = []

    for chunk, chunk_id in zip(
        prepared_chunks,
        chunk_ids
    ):

        if chunk_id not in existing_ids:

            new_documents.append(chunk)
            new_ids.append(chunk_id)

    if new_documents:

        vector_store.add_documents(
            documents=new_documents,
            ids=new_ids
        )

        print("New chunks added:", len(new_documents))

    else:

        print("All chunks already exist. No new indexing required.")

    print("Existing chunks skipped:", len(existing_ids))

    return vector_store


def get_index_summary(vector_store):

    collection = vector_store._collection

    total_chunks = collection.count()

    records = vector_store.get(
        include=["metadatas"]
    )

    document_ids = set()
    paper_names = set()

    for metadata in records.get("metadatas", []):

        if not metadata:
            continue

        document_id = metadata.get("document_id")

        file_name = metadata.get("file_name")

        if document_id:
            document_ids.add(document_id)

        if file_name:
            paper_names.add(file_name)

    return {
        "total_chunks": total_chunks,
        "total_papers": len(paper_names),
        "paper_names": sorted(paper_names),
        "document_ids": len(document_ids)
    }


if __name__ == "__main__":

    print("Loading research papers...")

    documents = load_multiple_pdfs(
        str(PROJECT_ROOT / "data" / "papers")
    )

    print("Total pages:", len(documents))

    print("\nSplitting documents...")

    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    print("\nCreating ChromaDB vector store...")

    vector_store = create_vector_store(chunks)

    summary = get_index_summary(vector_store)

    print("\n--------------------------------")
    print("CHROMADB INDEXING SUMMARY")
    print("--------------------------------")

    print("Total papers:", summary["total_papers"])
    print("Total chunks:", summary["total_chunks"])
    print("Unique document IDs:", summary["document_ids"])

    print("\nIndexed papers:")

    for paper in summary["paper_names"]:
        print("-", paper)

    print("\nStorage location:", CHROMA_DB_PATH)

    print("\nVector storage successful!")


