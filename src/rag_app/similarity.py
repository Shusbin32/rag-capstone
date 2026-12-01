import numpy as np

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return the cosine of the angle between two vectors (-1 to 1)."""

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        raise ValueError("Cannot compare a zero vector")

    return float(np.dot(a, b) / denominator)

def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return the straight-line distance between two vectors."""
    return float(np.linalg.norm(a - b))

def similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return the cosine similarity of every vector with every other vector."""

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Cannot compare a zero vector")

    unit_vectors = vectors / norms

    return unit_vectors @ unit_vectors.T