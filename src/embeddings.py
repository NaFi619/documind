from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the model once and reuse it."""
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return one normalized vector per text."""
    if not texts:
        return np.empty((0, 384), dtype="float32")  # MiniLM vector size
    vectors = get_model().encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vectors.astype("float32")


def embed_query(question: str) -> np.ndarray:
    """Return a 1 x 384 array for a question."""
    if not question.strip():
        raise ValueError("The question is empty.")
    return embed_texts([question])
