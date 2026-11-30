


import pymupdf
from pathlib import Path
from langchain_core.documents import Document


# --------------------------------------------------
# 1. Load a single PDF
# --------------------------------------------------

def load_pdf(file_path: str):

    pdf_path = Path(file_path)

    # Check whether PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    # Check file extension
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    # Check whether file is empty
    if pdf_path.stat().st_size == 0:
        raise ValueError(f"PDF file is empty: {pdf_path.name}")

    documents = []

    # Open PDF safely
    with pymupdf.open(pdf_path) as pdf:

        if len(pdf) == 0:
            raise ValueError(f"PDF contains no pages: {pdf_path.name}")

        # Extract text page by page
        for page_number, page in enumerate(pdf):

            text = page.get_text().strip()

            # Skip pages without extractable text
            if not text:
                continue

            # Create LangChain Document
            document = Document(
                page_content=text,
                metadata={
                    "source": str(pdf_path),
                    "file_name": pdf_path.name,
                    "page": page_number + 1
                }
            )

            documents.append(document)

    return documents


# --------------------------------------------------
# 2. Load multiple PDFs
# --------------------------------------------------

def load_multiple_pdfs(folder_path: str):

    folder = Path(folder_path)

    # Check folder existence
    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder_path}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Not a directory: {folder_path}"
        )

    # Find all PDF files
    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        raise ValueError("No PDF files found in the folder")

    all_documents = []

    # Process each PDF
    for pdf_file in pdf_files:

        try:
            print(f"\nProcessing: {pdf_file.name}")

            documents = load_pdf(str(pdf_file))

            all_documents.extend(documents)

            print(
                f"Successfully extracted "
                f"{len(documents)} pages"
            )

        except Exception as error:

            print(
                f"Failed to process "
                f"{pdf_file.name}: {error}"
            )

    if not all_documents:
        raise ValueError(
            "No readable PDF pages were extracted"
        )

    return all_documents


# --------------------------------------------------
# 3. Test PDF ingestion
# --------------------------------------------------

if __name__ == "__main__":

    documents = load_multiple_pdfs("data/papers")

    print("\n--------------------------------")
    print("PDF INGESTION SUMMARY")
    print("--------------------------------")

    print("Total extracted pages:", len(documents))

    # Display first three extracted pages
    for document in documents[:3]:

        print("\nMetadata:", document.metadata)

        print(
            "Content:",
            document.page_content[:200]
        )

