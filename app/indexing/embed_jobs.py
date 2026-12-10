import json
import os
from pathlib import Path

import numpy as np

from app.services.embedding_service import EmbeddingService


BASE_DIR = Path(__file__).resolve().parents[2]

# Use the unified dataset: original sample jobs + imported historical jobs.
INPUT_FILE = BASE_DIR / "data" / "processed" / "all_jobs.json"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
EMBEDDINGS_FILE = OUTPUT_DIR / "job_embeddings.npy"
JOB_IDS_FILE = OUTPUT_DIR / "job_ids.json"


def prepare_job_text(job: dict) -> str:
    """Convert one normalized job record into searchable text."""
    skills = job.get("skills") or []

    return "\n".join([
        f"Job Title: {job.get('title') or ''}",
        f"Company: {job.get('company') or ''}",
        f"Skills: {', '.join(skills)}",
        f"Description: {job.get('description') or ''}",
        f"Location: {job.get('location') or ''}",
        f"Experience: {job.get('experience_years') if job.get('experience_years') is not None else 'Not specified'}",
        f"Employment Type: {job.get('employment_type') or ''}",
    ]).strip()


def generate_job_embeddings():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Unified dataset not found: {INPUT_FILE}. "
            "Run: python -m app.indexing.prepare_all_jobs"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        jobs = json.load(file)

    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Unified job dataset is empty or invalid")

    job_ids = [job["job_id"] for job in jobs]

    if len(job_ids) != len(set(job_ids)):
        raise ValueError("Duplicate job IDs found in all_jobs.json")

    print(f"Loaded jobs: {len(jobs)}")

    job_texts = [prepare_job_text(job) for job in jobs]

    embedding_service = EmbeddingService()

    print("Generating embeddings. This may take several minutes...")
    embeddings = embedding_service.generate_embeddings(job_texts)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    expected_shape = (len(jobs), embedding_service.dimension)
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Embedding shape mismatch: expected {expected_shape}, "
            f"received {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Write temporary files first so an interrupted run does not leave
    # partially written final artifacts.
    embeddings_tmp = EMBEDDINGS_FILE.with_suffix(".npy.tmp")
    job_ids_tmp = JOB_IDS_FILE.with_suffix(".json.tmp")

    with embeddings_tmp.open("wb") as file:
        np.save(file, embeddings)

    with job_ids_tmp.open("w", encoding="utf-8") as file:
        json.dump(job_ids, file, indent=2)

    os.replace(embeddings_tmp, EMBEDDINGS_FILE)
    os.replace(job_ids_tmp, JOB_IDS_FILE)

    print("\n========== EMBEDDING REPORT ==========")
    print(f"Total jobs: {len(jobs)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dimensions: {embeddings.shape[1]}")
    print(f"Embeddings saved: {EMBEDDINGS_FILE}")
    print(f"Job IDs saved: {JOB_IDS_FILE}")


if __name__ == "__main__":
    generate_job_embeddings()
