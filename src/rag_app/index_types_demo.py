"""Compare an exact (flat) index with an approximate (HNSW) index."""

import time

import faiss
import numpy as np


DIMENSION = 128
NUM_VECTORS = 20_000
NUM_QUERIES = 200
TOP_K = 10


def make_vectors(count: int, rng: np.random.Generator) -> np.ndarray:
    """Create random vectors of length 1 (random data, for timing only)."""

    vectors = rng.standard_normal((count, DIMENSION)).astype(np.float32)
    faiss.normalize_L2(vectors)

    return vectors


def main() -> None:
    rng = np.random.default_rng(42)

    data = make_vectors(NUM_VECTORS, rng)
    queries = make_vectors(NUM_QUERIES, rng)

    flat = faiss.IndexFlatIP(DIMENSION)
    flat.add(data)

    hnsw = faiss.IndexHNSWFlat(DIMENSION, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efSearch = 128
    hnsw.add(data)

    start = time.perf_counter()
    _, exact_ids = flat.search(queries, TOP_K)
    flat_seconds = time.perf_counter() - start

    start = time.perf_counter()
    _, approx_ids = hnsw.search(queries, TOP_K)
    hnsw_seconds = time.perf_counter() - start

    recall = np.mean(
        [
            len(set(exact_ids[i]) & set(approx_ids[i])) / TOP_K
            for i in range(NUM_QUERIES)
        ]
    )

    print(f"Flat (exact): {flat_seconds * 1000:7.1f} ms for {NUM_QUERIES} queries")
    print(f"HNSW (approximate): {hnsw_seconds * 1000:7.1f} ms for {NUM_QUERIES} queries")
    print(f"Recall of HNSW compared with exact results: {recall:.2f}")


if __name__ == "__main__":
    main()