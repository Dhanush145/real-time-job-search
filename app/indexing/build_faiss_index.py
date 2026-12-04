import json
import numpy as np

from pathlib import Path

from app.services.faiss_service import FAISSService


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

INDEX_DIR = BASE_DIR / "data" / "faiss"

EMBEDDINGS_FILE = DATA_DIR / "job_embeddings.npy"

JOB_IDS_FILE = DATA_DIR / "job_ids.json"

INDEX_FILE = INDEX_DIR / "job_search.index"

MAPPING_FILE = INDEX_DIR / "vector_mapping.json"


def build_index():

    # Load embeddings
    embeddings = np.load(EMBEDDINGS_FILE)

    # Load job IDs
    with open(JOB_IDS_FILE, "r", encoding="utf-8") as file:
        job_ids = json.load(file)

    if embeddings.shape[0] != len(job_ids):
        raise ValueError("Job ID and embedding count mismatch")

    if len(set(job_ids)) != len(job_ids):
        raise ValueError("Duplicate job IDs detected")

    dimension = embeddings.shape[1]

    print(f"Loaded embeddings: {embeddings.shape}")
    print(f"Embedding dimension: {dimension}")

    # Create FAISS service
    service = FAISSService(dimension)

    # Assign integer IDs to jobs
    vector_ids = np.arange(
        len(job_ids),
        dtype=np.int64
    )

    # Add vectors
    service.add_embeddings(
        embeddings,
        vector_ids
    )

    # Save index
    service.save_index(str(INDEX_FILE))

    # Save ID mapping
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    mapping = {
        str(i): job_id
        for i, job_id in enumerate(job_ids)
    }

    with open(MAPPING_FILE, "w", encoding="utf-8") as file:
        json.dump(mapping, file, indent=4)

    print("\n========== FAISS INDEX REPORT ==========")
    print(f"Total vectors: {service.index.ntotal}")
    print(f"Dimensions: {dimension}")
    print(f"Index type: IndexIDMap2 + IndexFlatIP")
    print(f"Index file: {INDEX_FILE}")
    print(f"Mapping file: {MAPPING_FILE}")


if __name__ == "__main__":
    build_index()