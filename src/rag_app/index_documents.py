import logging

from rag_app.config import load_settings
from rag_app.embedding_demo import SENTENCES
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

        vectors = SentenceTransformerEmbedder(
            settings.embedding_model
        ).embed(SENTENCES)
        
        faiss_store = FaissStore(dimension=vectors.shape[1])
        faiss_store.add(SENTENCES, vectors)
        faiss_store.save(settings.vector_store_dir / "faiss")
        
        chroma_store = ChromaStore(settings.vector_store_dir / "chroma")
        chroma_store.add(SENTENCES, vectors)
        
        logger.info(
            "Indexing finished",
            extra={
                "context": {
                    "documents": len(SENTENCES),
                    "chroma_count": chroma_store.count(),
                }
            },
        )
        
    except RagAppError:
        logger.exception("Indexing failed")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

