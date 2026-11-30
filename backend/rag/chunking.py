
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.rag.ingestion import load_multiple_pdfs


def split_documents(documents):

    if not documents:
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    print("Loading research papers...")

    documents = load_multiple_pdfs("data/papers")

    print("\nSplitting documents...")

    chunks = split_documents(documents)

    print("\n--------------------------------")
    print("TEXT CHUNKING SUMMARY")
    print("--------------------------------")

    print("Total pages:", len(documents))
    print("Total chunks:", len(chunks))

    # Show sample chunks
    for index, chunk in enumerate(chunks[:5]):

        print(f"\nChunk {index + 1}")

        print("Metadata:", chunk.metadata)

        print("Content:", chunk.page_content[:300])

