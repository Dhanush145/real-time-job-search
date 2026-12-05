import pytest

from app.services.rrf_service import RRFService


def test_rrf_combines_rankings():

    service = RRFService(k=60)

    semantic_results = [
        {"job_id": "JOB001", "score": 0.95},
        {"job_id": "JOB002", "score": 0.85},
        {"job_id": "JOB003", "score": 0.75}
    ]

    keyword_results = [
        {"job_id": "JOB002", "score": 12.5},
        {"job_id": "JOB001", "score": 10.5},
        {"job_id": "JOB004", "score": 8.5}
    ]

    results = service.fuse(
        [semantic_results, keyword_results],
        top_k=4
    )

    assert len(results) == 4

    assert results[0]["job_id"] == "JOB001"
    assert results[1]["job_id"] == "JOB002"

    assert results[0]["rrf_score"] == pytest.approx(
        (1 / 61) + (1 / 62)
    )


def test_rrf_removes_duplicates():

    service = RRFService()

    results = service.fuse([
        [
            {"job_id": "JOB001", "score": 0.9},
            {"job_id": "JOB001", "score": 0.8}
        ]
    ])

    assert len(results) == 1


def test_rrf_invalid_top_k():

    service = RRFService()

    with pytest.raises(ValueError):
        service.fuse([], top_k=0)