
from backend.evaluation.ragas_embeddings import (
    RagasSentenceTransformerEmbeddings
)

embeddings = RagasSentenceTransformerEmbeddings()

vector = embeddings.embed_text(
    "Dense Passage Retrieval uses separate query and passage encoders."
)

print("Embedding test")
print("------------------------------")
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])
print("Embedding test completed!")
