
import json
import os
import threading

from pathlib import Path

import numpy as np

from app.models.job import Job


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
INDEX_DIR = BASE_DIR / "data" / "faiss"

FAISS_INDEX_PATH = INDEX_DIR / "job_search.index"
VECTOR_MAPPING_PATH = INDEX_DIR / "vector_mapping.json"
JOBS_PATH = DATA_DIR / "clean_jobs.json"


class IncrementalIndexingService:

    def __init__(self, hybrid_search_service):

        # Reuse the existing search components
        self.search_service = hybrid_search_service

        self.embedding_service = hybrid_search_service.embedding_service
        self.faiss_service = hybrid_search_service.faiss_service
        self.elasticsearch_service = hybrid_search_service.elasticsearch_service

        self.jobs_by_id = hybrid_search_service.jobs_by_id
        self.vector_mapping = hybrid_search_service.vector_mapping

        # Protect mutations within this process
        self.lock = threading.RLock()

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # JOB VALIDATION
    # --------------------------------------------------

    @staticmethod
    def validate_job(job_data: dict) -> dict:

        validated_job = Job.model_validate(job_data)

        return validated_job.model_dump(mode="json")

    # --------------------------------------------------
    # EMBEDDING GENERATION
    # --------------------------------------------------

    def generate_job_embedding(self, job: dict) -> np.ndarray:

        text = (
            f"Job Title: {job['title']} "
            f"Company: {job['company']} "
            f"Skills: {', '.join(job['skills'])} "
            f"Description: {job['description']} "
            f"Location: {job['location']} "
            f"Experience: {job['experience_years']} years "
            f"Employment Type: {job['employment_type']}"
        )

        embedding = self.embedding_service.generate_embedding(text)

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if embedding.shape[1] != self.faiss_service.dimension:
            raise ValueError("Embedding dimension mismatch")

        return embedding

    # --------------------------------------------------
    # VECTOR ID MANAGEMENT
    # --------------------------------------------------

    def get_next_vector_id(self) -> int:

        existing_ids = [
            int(vector_id)
            for vector_id in self.vector_mapping
        ]

        return max(existing_ids, default=-1) + 1

    def get_vector_id(self, job_id: str) -> int:

        for vector_id, mapped_job_id in self.vector_mapping.items():

            if mapped_job_id == job_id:
                return int(vector_id)

        raise KeyError(
            f"No FAISS vector mapping found for job: {job_id}"
        )

    # --------------------------------------------------
    # PERSISTENCE
    # --------------------------------------------------

    def persist_state(self):

        index_temp = FAISS_INDEX_PATH.with_suffix(".tmp")
        mapping_temp = VECTOR_MAPPING_PATH.with_suffix(".tmp")
        jobs_temp = JOBS_PATH.with_suffix(".tmp")

        try:

            # Save FAISS index to temporary file
            self.faiss_service.save_index(
                str(index_temp)
            )

            # Save vector mapping
            with open(
                mapping_temp,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    self.vector_mapping,
                    file,
                    indent=4
                )

            # Save job metadata
            jobs = list(self.jobs_by_id.values())

            with open(
                jobs_temp,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    jobs,
                    file,
                    indent=4
                )

            # Replace persistent files
            os.replace(index_temp, FAISS_INDEX_PATH)
            os.replace(mapping_temp, VECTOR_MAPPING_PATH)
            os.replace(jobs_temp, JOBS_PATH)

        finally:

            for path in (
                index_temp,
                mapping_temp,
                jobs_temp
            ):

                if path.exists():
                    path.unlink()

    # --------------------------------------------------
    # ADD JOB
    # --------------------------------------------------

    def add_job(self, job_data: dict) -> dict:

        with self.lock:

            job = self.validate_job(job_data)

            job_id = job["job_id"]

            if job_id in self.jobs_by_id:
                raise ValueError(
                    f"Job already exists: {job_id}"
                )

            embedding = self.generate_job_embedding(job)

            vector_id = self.get_next_vector_id()

            vector_added = False
            es_attempted = False

            try:

                # 1. Add vector to FAISS
                self.faiss_service.add_embeddings(
                    embedding,
                    np.array([vector_id], dtype=np.int64)
                )

                vector_added = True

                # 2. Update in-memory metadata
                self.jobs_by_id[job_id] = job

                self.vector_mapping[str(vector_id)] = job_id

                # 3. Index document in Elasticsearch
                es_attempted = True

                self.elasticsearch_service.index_jobs(
                    [job]
                )

                # 4. Persist all local index files
                self.persist_state()

                # Synchronize the live search service
                self.search_service.jobs_by_id = self.jobs_by_id
                self.search_service.vector_mapping = self.vector_mapping

                return {
                    "message": "Job added successfully",
                    "job_id": job_id,
                    "vector_id": vector_id
                }

            except Exception:

                # Compensating rollback
                if vector_added:

                    self.faiss_service.remove_embeddings(
                        np.array([vector_id], dtype=np.int64)
                    )

                self.jobs_by_id.pop(job_id, None)
                self.vector_mapping.pop(str(vector_id), None)

                if es_attempted:

                    try:
                        self.elasticsearch_service.delete_job(job_id)
                    except Exception:
                        pass

                self.search_service.jobs_by_id = self.jobs_by_id
                self.search_service.vector_mapping = self.vector_mapping

                raise

    # --------------------------------------------------
    # UPDATE JOB
    # --------------------------------------------------

    def update_job(
        self,
        job_id: str,
        updated_data: dict
    ) -> dict:

        with self.lock:

            if job_id not in self.jobs_by_id:
                raise KeyError(f"Job not found: {job_id}")

            job = self.validate_job(updated_data)

            if job["job_id"] != job_id:
                raise ValueError(
                    "Job ID cannot be changed during an update"
                )

            old_job = self.jobs_by_id[job_id]

            vector_id = self.get_vector_id(job_id)

            old_embedding = self.generate_job_embedding(old_job)
            new_embedding = self.generate_job_embedding(job)

            old_vector_removed = False
            new_vector_added = False
            es_attempted = False

            try:

                # 1. Remove old vector
                removed = self.faiss_service.remove_embeddings(
                    np.array([vector_id], dtype=np.int64)
                )

                if removed != 1:
                    raise RuntimeError(
                        "Could not remove existing FAISS vector"
                    )

                old_vector_removed = True

                # 2. Add updated vector using the same ID
                self.faiss_service.add_embeddings(
                    new_embedding,
                    np.array([vector_id], dtype=np.int64)
                )

                new_vector_added = True

                # 3. Update metadata
                self.jobs_by_id[job_id] = job

                # 4. Replace Elasticsearch document
                es_attempted = True

                self.elasticsearch_service.index_jobs(
                    [job]
                )

                # 5. Persist
                self.persist_state()

                self.search_service.jobs_by_id = self.jobs_by_id
                self.search_service.vector_mapping = self.vector_mapping

                return {
                    "message": "Job updated successfully",
                    "job_id": job_id,
                    "vector_id": vector_id
                }

            except Exception:

                # Restore FAISS vector
                if new_vector_added:

                    self.faiss_service.remove_embeddings(
                        np.array([vector_id], dtype=np.int64)
                    )

                if old_vector_removed:

                    self.faiss_service.add_embeddings(
                        old_embedding,
                        np.array([vector_id], dtype=np.int64)
                    )

                # Restore metadata
                self.jobs_by_id[job_id] = old_job

                # Restore Elasticsearch document
                if es_attempted:

                    try:
                        self.elasticsearch_service.index_jobs(
                            [old_job]
                        )
                    except Exception:
                        pass

                self.search_service.jobs_by_id = self.jobs_by_id
                self.search_service.vector_mapping = self.vector_mapping

                raise

    # --------------------------------------------------
    # DELETE JOB
    # --------------------------------------------------

    def delete_job(self, job_id: str) -> dict:

        with self.lock:

            if job_id not in self.jobs_by_id:
                raise KeyError(f"Job not found: {job_id}")

            old_job = self.jobs_by_id[job_id]

            vector_id = self.get_vector_id(job_id)

            old_embedding = self.generate_job_embedding(old_job)

            vector_removed = False
            es_attempted = False

            try:

                # 1. Remove vector
                removed = self.faiss_service.remove_embeddings(
                    np.array([vector_id], dtype=np.int64)
                )

                if removed != 1:
                    raise RuntimeError(
                        "Could not remove existing FAISS vector"
                    )

                vector_removed = True

                # 2. Delete Elasticsearch document
                es_attempted = True

                self.elasticsearch_service.delete_job(job_id)

                # 3. Remove local metadata and mapping
                del self.jobs_by_id[job_id]

                del self.vector_mapping[str(vector_id)]

                # 4. Persist
                self.persist_state()

                self.search_service.jobs_by_id = self.jobs_by_id
                self.search_service.vector_mapping = self.vector_mapping

                return {
                    "message": "Job deleted successfully",
                    "job_id": job_id,
                    "vector_id": vector_id
                }

            except Exception:

                # Restore FAISS vector
                if vector_removed:

                    self.faiss_service.add_embeddings(
                        old_embedding,
                        np.array([vector_id], dtype=np.int64)
                    )

                # Restore metadata
                self.jobs_by_id[job_id] = old_job

                self.vector_mapping[str(vector_id)] = job_id

                # Restore Elasticsearch document
                if es_attempted:

                    try:
                        self.elasticsearch_service.index_jobs(
                            [old_job]
                        )
                    except Exception:
                        pass

                self.search_service.jobs_by_id = self.jobs_by_id
                self.search_service.vector_mapping = self.vector_mapping

                raise
