import logging
import numpy as np

from rag_app.config import load_settings
from rag_app.embeddings import SentenceTransformerEmbedder
from rag_app.exceptions import RagAppError
from rag_app.logging_config import setup_logging
from rag_app.search import semantic_search
from rag_app.similarity import similarity_matrix

SENTENCES = [
    "Students can get their money back within 7 days of enrolment.",
    "Fees are refunded if you cancel before attending two classes.",
    "Classes run every weekday from 6 PM to 7 PM.",
    "Each session lasts exactly one hour.",
    "Learners receive a certificate after completing the capstone project.",
    "The cat slept on the warm windowsill all afternoon.",
    "My dog loves playing fetch in the park.",
    "Python virtual environments isolate project dependencies.",
    "Refunds are never given under any circumstances.",
    "The course lasts 10 weeks.",
    "The course lasts 20 weeks."
    
]

logger = logging.getLogger(__name__)

QUERIES = [
    "How can I get a refund?",
    "When are the lessons held?",
    "Which animal likes sleeping in the sun?",
    "How long is the course?",
    "What is the price of a new laptop?",
    
]

def main() -> int:
    setup_logging()
    try:
        settings = load_settings()
        setup_logging(settings.log_level.value)
        
        embedder = SentenceTransformerEmbedder(settings.embedding_model)

        vectors = embedder.embed(SENTENCES)
        query_vectors = embedder.embed(QUERIES)
        
    except RagAppError:
        logger.exception("Embedding demo failed")
        return 1
    
    print(
        f"Embedded {vectors.shape[0]} sentences into vectors of length "
        f"{vectors.shape[1]}"
    )
    
    np.set_printoptions(
        precision=2,
        suppress=True,
        linewidth=120
    )
    
    
    print("\nSimilarity matrix (row i compared with column i):")
    print(similarity_matrix(vectors))
    
    for query , query_vector in zip(QUERIES, query_vectors):
        print(f"\n Query: {query}")
        
        for result in semantic_search(
            query_vector,
            vectors,
            SENTENCES,
            top_k=2   
        ):
            print(f" {result.rank}. [{result.score:.2f}] {result.text}")
            
    return 0
    
if __name__ == "__main__":
    raise SystemExit(main())
    
