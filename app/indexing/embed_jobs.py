import json
from pathlib import Path

import numpy as np

from app.services.embedding_service import EmbeddingService


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "clean_jobs.json"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

EMBEDDINGS_FILE = OUTPUT_DIR / "job_embeddings.npy"

JOB_IDS_FILE = OUTPUT_DIR / "job_ids.json"


def prepare_job_text(job: dict) -> str:
    """
    Combine important job fields into one searchable document.
    """

    return f"""
    Job Title: {job['title']}

    Company: {job['company']}

    Skills: {', '.join(job['skills'])}

    Description: {job['description']}

    Location: {job['location']}

    Experience: {job['experience_years']} years

    Employment Type: {job['employment_type']}
    """.strip()


def generate_job_embeddings():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        jobs = json.load(file)

    if not jobs:
        raise ValueError("No jobs available for embedding generation")

    print(f"Loaded {len(jobs)} jobs")

    # Prepare text documents
    job_texts = [
        prepare_job_text(job)
        for job in jobs
    ]

    # Initialize embedding service
    embedding_service = EmbeddingService()

    # Generate vectors
    embeddings = embedding_service.generate_embeddings(job_texts)

    # Validate dimensions
    assert embeddings.shape == (
        len(jobs),
        embedding_service.dimension
    )

    # Save embeddings
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(EMBEDDINGS_FILE, embeddings)

    # Save corresponding job IDs
    job_ids = [
        job["job_id"]
        for job in jobs
    ]

    with open(JOB_IDS_FILE, "w", encoding="utf-8") as file:
        json.dump(job_ids, file, indent=4)

    print("\n========== EMBEDDING REPORT ==========")

    print(f"Total jobs: {len(jobs)}")

    print(f"Embedding shape: {embeddings.shape}")

    print(f"Vector dimensions: {embeddings.shape[1]}")

    print(f"Embeddings saved: {EMBEDDINGS_FILE}")

    print(f"Job IDs saved: {JOB_IDS_FILE}")


if __name__ == "__main__":
    generate_job_embeddings()