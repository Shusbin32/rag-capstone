import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from rag_app.exceptions import VectorStoreError
from rag_app.search import SearchResult

logger = logging.getLogger(__name__)

logging.getLogger("faiss").setLevel(logging.WARNING)

class FaissStore:
    def __init__(
        self,
        dimension: int,
        index: Any = None,
        texts: list[str] | None = None
    ) -> None:
        import faiss

        self._faiss = faiss
        self.index = index if index is not None else faiss.IndexFlatIP(dimension)
        self.texts: list[str] = texts if texts is not None else []
        
    def add(self, texts: list[str], vectors: np.ndarray) -> None:
    
            if len(texts) != len(vectors):
                raise VectorStoreError("texts and vectors must have the same length")
    
            self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))
            self.texts.extend(texts)  
            
    def search(
    self, query_vector: np.ndarray, top_k: int = 3
    ) -> list[SearchResult]:
         if not self.texts:
                         return []
                     
         query = np.ascontiguousarray(
                  query_vector, dtype=np.float32
                  ).reshape(1, -1)   
                  
         scores, ids = self.index.search(
                    query, min(top_k, len(self.texts))
                 ) 
          
         return [
            SearchResult(
                text=self.texts[i],
                score=float(score),
                rank=rank
            )
            for rank, (score, i) in enumerate(
                zip(scores[0], ids[0]), start=1
            )
            if i != -1
         ]
         
    def save(self, folder: Path) -> None:
            folder.mkdir(parents=True, exist_ok=True)
    
            self._faiss.write_index(
                self.index, str(folder / "index.faiss")
            )
    
            (folder / "texts.json").write_text(
                json.dumps(self.texts), encoding="utf-8"
            )
    
            logger.info(
                "FAISS index saved",
                extra={"context": {"folder": str(folder)}}
            )
            
    @classmethod
    def load(cls, folder: Path) -> "FaissStore":
      import faiss
      
      index_file = folder / "index.faiss"
      texts_file = folder / "texts.json"
      
      if not index_file.is_file() or not texts_file.is_file():
             raise VectorStoreError(
              f"No saved FAISS index in {folder}. "
              "Run the indexing script first."
              )
      index = faiss.read_index(str(index_file))
      texts = json.loads(
            texts_file.read_text(encoding="utf-8")
            )
      return cls(dimension=index.d, index=index, texts=texts)
  
class ChromaStore:
    """Persistent vector search with ChromaDB."""

    def __init__(
        self, folder: Path, collection_name: str = "documents"
    ) -> None:
        import chromadb

        client = chromadb.PersistentClient(path=str(folder))

        self._collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
    def add(
            self, texts: list[str], vectors: np.ndarray
        ) -> None:
            """Add or update texts. The same text always gets the same id."""
    
            if len(texts) != len(vectors):
                raise VectorStoreError(
                    "texts and vectors must have the same length"
                )
    
            ids = [
                hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
                for text in texts
            ]
    
            self._collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=vectors.tolist()
            )
            
    def search(
        self, query_vector: np.ndarray, top_k: int = 3
            ) -> list[SearchResult]:
        
        count = self._collection.count()

        if count == 0:
         return []
     
        result = self._collection.query(
                query_embeddings=[query_vector.tolist()],
                n_results=min(top_k, count)
                )
        documents = result["documents"][0]
        distances = result["distances"][0]
        
        return [
            SearchResult(
                text=document,
                score=1.0 - distance,
                rank=rank
            )
            for rank, (document, distance) in enumerate(
            zip(documents, distances), start=1
            )
        ]
    def count(self) -> int:
        return self._collection.count()