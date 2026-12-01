import logging
from typing import Any
import numpy as np
from rag_app.exceptions import EmbeddingError

logger = logging.getLogger(__name__)

class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        
    def _load_model(self) -> Any:
        if self._model is None:
             try:
                from sentence_transformers import SentenceTransformer
             except ImportError as exc:
              raise EmbeddingError(
                "sentence-transformers is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc
            
              logger.info(
            "Loading embedding model",
            extra={"context": {"model": self.model_name}}
             )
             try:
               self._model = SentenceTransformer(self.model_name)
             except OSError as exc:
              raise EmbeddingError(
                f"Could not load model: {self.model_name}"
            ) from exc

        return self._model
        
    def embed(self, texts: list[str]) -> np.ndarray:
         if not texts:
          raise EmbeddingError("There are no texts to embed")
      
         model = self._load_model()
         
         
         vectors = model.encode(
                  texts,
                  normalize_embeddings=True,
                  show_progress_bar=False
                )
         return np.asarray(vectors, dtype=np.float32)
        
    

    
    
    