from dataclasses import dataclass
import numpy as np
from rag_app.similarity import cosine_similarity

@dataclass
class SearchResult:
    """One search hit: the text, its similarity score and its rank."""

    text: str
    score: float
    rank: int
    
def semantic_search(
    query_vector: np.ndarray,
    doc_vectors: np.ndarray,
    texts: list[str],
    top_k: int = 3,
) -> list[SearchResult]:
    if len(texts) != len(doc_vectors):
        raise ValueError("texts and doc_vectors must have the same length")

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    scores = np.array([
        cosine_similarity(query_vector, vector)
        for vector in doc_vectors
    ])
    best_first = np.argsort(scores)[::-1][:top_k]

    return [
        SearchResult(
            text=texts[index],
            score=float(scores[index]),
            rank=rank,
        )
        for rank, index in enumerate(best_first, start=1)
    ]
   