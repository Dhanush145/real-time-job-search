import numpy as np
import pytest

from app.services.reranker import CrossEncoderReranker


def create_reranker(scores):

    reranker = CrossEncoderReranker.__new__(
        CrossEncoderReranker
    )

    class MockModel:

        def predict(self, pairs, **kwargs):
            return np.array(scores, dtype=np.float32)

    reranker.model = MockModel()

    return reranker


def create_candidate(job_id, title):

    return {
        "job_id": job_id,
        "job": {
            "job_id": job_id,
            "title": title,
            "company": "Test Company",
            "skills": ["python"],
            "description": "Build applications",
            "location": "Bengaluru",
            "experience_years": 2,
            "employment_type": "Full-time"
        },
        "rrf_score": 0.03,
        "retrieved_by": ["FAISS", "BM25"],
        "source_scores": {}
    }


def test_reranker_orders_by_score():

    reranker = create_reranker([0.2, 0.9, 0.5])

    candidates = [
        create_candidate("JOB001", "Backend Developer"),
        create_candidate("JOB002", "ML Engineer"),
        create_candidate("JOB003", "Data Scientist")
    ]

    results = reranker.rerank(
        "Machine learning engineer",
        candidates,
        top_k=3
    )

    assert results[0]["job_id"] == "JOB002"
    assert results[1]["job_id"] == "JOB003"
    assert results[2]["job_id"] == "JOB001"


def test_reranker_top_k():

    reranker = create_reranker([0.9, 0.8, 0.7])

    candidates = [
        create_candidate("JOB001", "Backend Developer"),
        create_candidate("JOB002", "ML Engineer"),
        create_candidate("JOB003", "Data Scientist")
    ]

    results = reranker.rerank(
        "Python developer",
        candidates,
        top_k=2
    )

    assert len(results) == 2


def test_reranker_empty_candidates():

    reranker = create_reranker([])

    results = reranker.rerank(
        "Python developer",
        [],
        top_k=5
    )

    assert results == []


def test_reranker_invalid_query():

    reranker = create_reranker([0.5])

    with pytest.raises(ValueError):
        reranker.rerank(
            "",
            [create_candidate("JOB001", "Python Developer")]
        )