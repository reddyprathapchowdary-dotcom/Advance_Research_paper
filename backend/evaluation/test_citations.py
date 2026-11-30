
from backend.rag.generation import validate_citations


sources = [
    {"source": 1, "file_name": "paper1.pdf", "page": 1},
    {"source": 2, "file_name": "paper2.pdf", "page": 5},
    {"source": 3, "file_name": "paper3.pdf", "page": 8}
]

answer = """
DPR uses two BERT encoders [Source 1, 2].

It retrieves relevant documents using dense vectors [Source 3].

This is an invalid citation [Source 9].
"""

result = validate_citations(answer, sources)

print("Normalized answer:")
print(result["answer"])

print("\nValid sources:")
print(result["sources"])

print("\nCitation count:")
print(result["citation_count"])

print("\nInvalid citations:")
print(result["invalid_citations"])

assert result["citation_count"] == 3
assert result["invalid_citations"] == [9]

print("\nAll citation tests passed!")
