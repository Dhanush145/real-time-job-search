from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingService:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        self.dimension = self.model.get_embedding_dimension()

        print(f"Model loaded. Dimension: {self.dimension}")

    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        """

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding.astype(np.float32)

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts.
        """

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embeddings.astype(np.float32)

    def calculate_similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Calculate cosine similarity.
        Embeddings are normalized, so dot product = cosine similarity.
        """

        return np.dot(
            document_embeddings,
            query_embedding
        )
        
    
    
    def warm_up(self):
        """Run one inference during startup to initialize the model."""

        self.model.encode(
            "Warmup query for semantic job search",
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        print("Embedding model warm-up completed.")
