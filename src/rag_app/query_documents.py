import logging

from rag_app.config import load_settings
from rag_app.embedding_demo import QUERIES
from rag_app.embeddings import SentenceTransformerEmbedder
from rag_app.exceptions import RagAppError
from rag_app.logging_config import setup_logging
from rag_app.vector_stores import ChromaStore, FaissStore

logger = logging.getLogger(__name__)

def main() -> int:
    setup_logging()

    try:
        settings = load_settings()
        setup_logging(settings.log_level.value)
        
        faiss_store = FaissStore.load(
            settings.vector_store_dir / "faiss"
        )

        chroma_store = ChromaStore(
            settings.vector_store_dir / "chroma"
        )
        
        query_vectors = SentenceTransformerEmbedder(
            settings.embedding_model
        ).embed(QUERIES)
        
        for query, query_vector in zip(QUERIES, query_vectors):
            print(f"\nQuery: {query}")

            for name, store in (
                ("FAISS ", faiss_store),
                ("Chroma", chroma_store),
            ):
                for result in store.search(query_vector, top_k=2):
                    print(
                        f" {name} {result.rank}. "
                        f"[{result.score:.2f}] {result.text}"
                    )
                    
    except RagAppError:
        logger.exception("Querying failed")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())