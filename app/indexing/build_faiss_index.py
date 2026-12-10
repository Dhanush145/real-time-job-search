import json
from pathlib import Path

import numpy as np

from app.services.faiss_service import FAISSService


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
INDEX_DIR = BASE_DIR / "data" / "faiss"

EMBEDDINGS_FILE = DATA_DIR / "job_embeddings.npy"
JOB_IDS_FILE = DATA_DIR / "job_ids.json"

INDEX_FILE = INDEX_DIR / "job_search.index"
MAPPING_FILE = INDEX_DIR / "vector_mapping.json"


def build_index():
    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"Embeddings not found: {EMBEDDINGS_FILE}. "
            "Run: python -m app.indexing.embed_jobs"
        )

    if not JOB_IDS_FILE.exists():
        raise FileNotFoundError(
            f"Job ID file not found: {JOB_IDS_FILE}. "
            "Run: python -m app.indexing.embed_jobs"
        )

    embeddings = np.load(EMBEDDINGS_FILE).astype(np.float32, copy=False)

    with JOB_IDS_FILE.open("r", encoding="utf-8") as file:
        job_ids = json.load(file)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")

    if embeddings.shape[0] != len(job_ids):
        raise ValueError(
            f"Job ID and embedding count mismatch: "
            f"{len(job_ids)} IDs vs {embeddings.shape[0]} vectors"
        )

    if not job_ids:
        raise ValueError("No job IDs available for FAISS indexing")

    if len(set(job_ids)) != len(job_ids):
        raise ValueError("Duplicate job IDs detected")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values")

    dimension = embeddings.shape[1]

    print(f"Loaded embeddings: {embeddings.shape}")
    print(f"Embedding dimension: {dimension}")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    service = FAISSService(dimension)

    vector_ids = np.arange(len(job_ids), dtype=np.int64)

    service.add_embeddings(embeddings, vector_ids)

    mapping = {
        str(vector_id): job_id
        for vector_id, job_id in enumerate(job_ids)
    }

    # Save to temporary files, then replace the final artifacts.
    index_tmp = INDEX_DIR / "job_search.index.tmp"
    mapping_tmp = INDEX_DIR / "vector_mapping.json.tmp"

    service.save_index(str(index_tmp))

    with mapping_tmp.open("w", encoding="utf-8") as file:
        json.dump(mapping, file, indent=2)

    index_tmp.replace(INDEX_FILE)
    mapping_tmp.replace(MAPPING_FILE)

    print("\n========== FAISS INDEX REPORT ==========")
    print(f"Total vectors: {service.index.ntotal}")
    print(f"Expected vectors: {len(job_ids)}")
    print(f"Dimensions: {dimension}")
    print("Index type: IndexIDMap2 + IndexFlatIP")
    print(f"Index file: {INDEX_FILE}")
    print(f"Mapping file: {MAPPING_FILE}")


if __name__ == "__main__":
    build_index()
