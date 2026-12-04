import pytest

from app.models.job import Job
from app.indexing.ingest import normalize_job


def test_valid_job():
    job = Job(
        job_id="JOB100",
        title="Python Developer",
        company="Test Company",
        description="Build backend APIs",
        skills=["Python", "FastAPI"],
        location="Bengaluru",
        experience_years=2
    )

    assert job.job_id == "JOB100"
    assert job.experience_years == 2


def test_job_normalization():
    job = Job(
        job_id="JOB101",
        title=" Python Developer ",
        company="Test Company",
        description="Build   backend APIs",
        skills=["Python", "FastAPI", "Python"],
        location=" Bengaluru ",
        experience_years=1
    )

    result = normalize_job(job)

    assert result["title"] == "Python Developer"
    assert result["location"] == "Bengaluru"
    assert result["skills"] == ["python", "fastapi"]


def test_invalid_job():
    with pytest.raises(Exception):
        Job(
            job_id="JOB102",
            title="Python Developer",
            company="Test Company",
            description="Build APIs",
            location="Bengaluru",
            experience_years="five"
        )