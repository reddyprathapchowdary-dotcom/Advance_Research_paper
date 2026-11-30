
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from ragas.embeddings import BaseRagasEmbedding


@lru_cache(maxsize=1)
def load_sentence_transformer():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )


class RagasSentenceTransformerEmbeddings(BaseRagasEmbedding):

    def __init__(self):
        super().__init__()
        self.model = load_sentence_transformer()

    def embed_text(self, text: str, **kwargs) -> list[float]:
        vector = self.model.encode(
            text,
            normalize_embeddings=True
        )
        return vector.tolist()

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return self.embed_text(text, **kwargs)
