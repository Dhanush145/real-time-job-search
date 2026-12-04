import json

from pathlib import Path

from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FAISSService


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"

INDEX_DIR = BASE_DIR / "data" / "faiss"


def run_search(query: str, top_k: int = 5):

    # Load job records
    with open(DATA_DIR / "clean_jobs.json", "r", encoding="utf-8") as file:
        jobs = json.load(file)

    # Load vector mapping
    with open(INDEX_DIR / "vector_mapping.json", "r", encoding="utf-8") as file:
        mapping = json.load(file)

    # Initialize embedding service
    embedding_service = EmbeddingService()

    # Initialize FAISS
    faiss_service = FAISSService(
        embedding_service.dimension
    )

    # Load existing index
    faiss_service.load_index(
        str(INDEX_DIR / "job_search.index")
    )

    # Generate query embedding
    query_embedding = embedding_service.generate_embedding(
        query
    )

    # Search FAISS
    results = faiss_service.search(
        query_embedding,
        top_k
    )

    # Create job lookup
    jobs_by_id = {
        job["job_id"]: job
        for job in jobs
    }

    print("\n========== FAISS SEARCH RESULTS ==========")
    print(f"Query: {query}\n")

    for rank, result in enumerate(results, start=1):

        vector_id = str(result["vector_id"])

        job_id = mapping[vector_id]

        job = jobs_by_id[job_id]

        print(f"Rank: {rank}")
        print(f"Job ID: {job_id}")
        print(f"Title: {job['title']}")
        print(f"Company: {job['company']}")
        print(f"Location: {job['location']}")
        print(f"Similarity: {result['score']:.4f}")
        print("-" * 45)


if __name__ == "__main__":

    run_search(
        "I want to develop artificial intelligence and NLP applications using Python",
        top_k=5
    )