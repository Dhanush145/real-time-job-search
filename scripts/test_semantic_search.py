import json
import numpy as np

from pathlib import Path

from app.services.embedding_service import EmbeddingService


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"


def semantic_search(query: str, top_k: int = 5):

    # Load jobs
    with open(DATA_DIR / "clean_jobs.json", "r", encoding="utf-8") as file:
        jobs = json.load(file)

    # Load embeddings
    embeddings = np.load(DATA_DIR / "job_embeddings.npy")

    # Initialize model
    service = EmbeddingService()

    # Generate query vector
    query_embedding = service.generate_embedding(query)

    # Calculate similarity
    scores = service.calculate_similarity(
        query_embedding,
        embeddings
    )

    # Rank results
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    print("\n========== SEARCH RESULTS ==========")
    print(f"Query: {query}\n")

    for rank, index in enumerate(ranked_indices, start=1):

        job = jobs[index]

        print(f"Rank: {rank}")
        print(f"Job: {job['title']}")
        print(f"Company: {job['company']}")
        print(f"Location: {job['location']}")
        print(f"Similarity: {scores[index]:.4f}")
        print("-" * 40)


if __name__ == "__main__":

    semantic_search(
        "I want to develop artificial intelligence and NLP applications using Python",
        top_k=5
    )