
import numpy as np
import pytest

from unittest.mock import MagicMock

from app.indexing.incremental_indexer import (
    IncrementalIndexingService
)



def create_service():

    service = IncrementalIndexingService.__new__(
        IncrementalIndexingService
    )

    service.search_service = MagicMock()

    service.embedding_service = MagicMock()

    service.faiss_service = MagicMock()
    service.faiss_service.dimension = 3

    # Simulate successful FAISS deletion
    service.faiss_service.remove_embeddings.return_value = 1

    service.elasticsearch_service = MagicMock()

    service.jobs_by_id = {}

    service.vector_mapping = {}

    import threading
    service.lock = threading.RLock()

    service.generate_job_embedding = MagicMock(
        return_value=np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32
        )
    )

    service.persist_state = MagicMock()

    return service



def sample_job():

    return {
        "job_id": "JOB100",
        "title": "Python Backend Developer",
        "company": "Test Company",
        "description": "Build backend applications",
        "skills": ["python", "fastapi"],
        "location": "Bengaluru",
        "experience_years": 2,
        "employment_type": "Full-time",
        "salary_min": 500000,
        "salary_max": 1000000,
        "created_at": None,
        "updated_at": None
    }


def test_add_job():

    service = create_service()

    result = service.add_job(sample_job())

    assert result["job_id"] == "JOB100"
    assert result["vector_id"] == 0

    assert "JOB100" in service.jobs_by_id
    assert service.vector_mapping["0"] == "JOB100"

    service.faiss_service.add_embeddings.assert_called_once()
    service.elasticsearch_service.index_jobs.assert_called_once()
    service.persist_state.assert_called_once()


def test_add_duplicate_job():

    service = create_service()

    service.jobs_by_id["JOB100"] = sample_job()

    with pytest.raises(ValueError):
        service.add_job(sample_job())


def test_update_job():

    service = create_service()

    original = sample_job()

    service.jobs_by_id["JOB100"] = original
    service.vector_mapping["0"] = "JOB100"

    updated = sample_job()
    updated["title"] = "Senior Python Backend Developer"

    result = service.update_job("JOB100", updated)

    assert result["job_id"] == "JOB100"

    assert (
        service.jobs_by_id["JOB100"]["title"]
        == "Senior Python Backend Developer"
    )

    service.faiss_service.remove_embeddings.assert_called_once()
    service.faiss_service.add_embeddings.assert_called_once()
    service.elasticsearch_service.index_jobs.assert_called_once()


def test_update_missing_job():

    service = create_service()

    with pytest.raises(KeyError):
        service.update_job("UNKNOWN", sample_job())


def test_delete_job():

    service = create_service()

    service.jobs_by_id["JOB100"] = sample_job()
    service.vector_mapping["0"] = "JOB100"

    result = service.delete_job("JOB100")

    assert result["job_id"] == "JOB100"

    assert "JOB100" not in service.jobs_by_id
    assert "0" not in service.vector_mapping

    service.faiss_service.remove_embeddings.assert_called_once()
    service.elasticsearch_service.delete_job.assert_called_once()
    service.persist_state.assert_called_once()


def test_delete_missing_job():

    service = create_service()

    with pytest.raises(KeyError):
        service.delete_job("UNKNOWN")
