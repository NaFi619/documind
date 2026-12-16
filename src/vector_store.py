import faiss
import numpy as np

from config import TOP_K
from src.document_processor import Chunk


class VectorStore:
    """A FAISS index plus the chunk behind each vector."""

    def __init__(self, dimension: int = 384) -> None:
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[Chunk] = []

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("Need exactly one vector per chunk.")
        if not chunks:
            return
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(
        self, query: np.ndarray, top_k: int = TOP_K
    ) -> list[tuple[Chunk, float]]:
        """Return up to top_k (chunk, score) pairs, best first."""
        if query.shape != (1, self.index.d):
            raise ValueError(f"Query must have shape (1, {self.index.d}).")
        if not self.chunks:
            return []
        k = min(top_k, len(self.chunks))
        scores, ids = self.index.search(query, k)
        return [
            (self.chunks[i], float(score))
            for i, score in zip(ids[0], scores[0])
        ]
