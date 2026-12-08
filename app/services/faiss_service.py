import faiss
import numpy as np

from pathlib import Path


class FAISSService:

    def __init__(self, dimension: int):

        self.dimension = dimension

        # Inner product index for normalized embeddings
        base_index = faiss.IndexFlatIP(dimension)

        # Allows us to assign stable integer IDs to vectors
        self.index = faiss.IndexIDMap2(base_index)

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        vector_ids: np.ndarray
    ):

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        vector_ids = np.asarray(
            vector_ids,
            dtype=np.int64
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        if len(embeddings) != len(vector_ids):
            raise ValueError("Vector and ID count mismatch")

        if len(np.unique(vector_ids)) != len(vector_ids):
            raise ValueError("Duplicate vector IDs detected")

        # Ensure unit-normalized vectors
        norms = np.linalg.norm(embeddings, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError("Embeddings must be normalized")

        self.index.add_with_ids(
            embeddings,
            vector_ids
        )

        print(f"Added {len(embeddings)} vectors")
        
    
    def remove_embeddings(self, vector_ids: np.ndarray) -> int:
        """
        Remove vectors from the FAISS index using their IDs.

        Returns:
            Number of vectors successfully removed.
        """

        vector_ids = np.asarray(vector_ids, dtype=np.int64)

        if vector_ids.ndim != 1:
            raise ValueError("Vector IDs must be a 1D array")

        if np.any(vector_ids < 0):
            raise ValueError("Vector IDs cannot be negative")

        if len(np.unique(vector_ids)) != len(vector_ids):
            raise ValueError("Duplicate vector IDs detected")

        if len(vector_ids) == 0:
            return 0

        removed_count = self.index.remove_ids(vector_ids)

        print(f"Removed {removed_count} vectors")

        return int(removed_count)

    

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ):

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape != (1, self.dimension):
            raise ValueError("Invalid query embedding shape")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.index.ntotal == 0:
            return []

        top_k = min(top_k, self.index.ntotal)

        scores, vector_ids = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, vector_id in zip(
            scores[0],
            vector_ids[0]
        ):

            if vector_id == -1:
                continue

            results.append({
                "vector_id": int(vector_id),
                "score": float(score)
            })

        return results

    def save_index(self, filepath: str):

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(path)
        )

        print(f"FAISS index saved: {path}")

    def load_index(self, filepath: str):

        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(path)

        loaded_index = faiss.read_index(str(path))

        if loaded_index.d != self.dimension:
            raise ValueError("Loaded index dimension mismatch")

        self.index = loaded_index

        print(f"FAISS index loaded: {path}")
        print(f"Total vectors: {self.index.ntotal}")