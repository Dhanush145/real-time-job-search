import json
import re
from pathlib import Path

from app.models.job import Job


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_FILE = BASE_DIR / "data" / "raw" / "jobs.json"
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "clean_jobs.json"


def clean_text(text: str) -> str:
    """Remove unnecessary whitespace and normalize text."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_job(job: Job) -> dict:
    """Normalize a validated job record."""

    data = job.model_dump()

    data["title"] = clean_text(data["title"])
    data["company"] = clean_text(data["company"])
    data["description"] = clean_text(data["description"])
    data["location"] = clean_text(data["location"])

    data["skills"] = list(
        dict.fromkeys(
            clean_text(skill).lower()
            for skill in data["skills"]
            if skill.strip()
        )
    )

    data["employment_type"] = clean_text(
        data["employment_type"]
    )

    return data


def ingest_jobs():
    """Load, validate, clean and save job listings."""

    with open(RAW_FILE, "r", encoding="utf-8") as file:
        raw_jobs = json.load(file)

    processed_jobs = []
    seen_ids = set()

    for index, raw_job in enumerate(raw_jobs):

        try:
            # Validate using Pydantic
            job = Job(**raw_job)

            # Remove duplicate IDs
            if job.job_id in seen_ids:
                print(f"Duplicate skipped: {job.job_id}")
                continue

            # Basic data quality checks
            if not job.title.strip():
                raise ValueError("Job title cannot be empty")

            if not job.description.strip():
                raise ValueError("Description cannot be empty")

            if job.salary_min is not None and job.salary_min < 0:
                raise ValueError("Invalid minimum salary")

            if job.salary_max is not None and job.salary_max < 0:
                raise ValueError("Invalid maximum salary")

            if (
                job.salary_min is not None
                and job.salary_max is not None
                and job.salary_min > job.salary_max
            ):
                raise ValueError("Minimum salary exceeds maximum salary")

            cleaned_job = normalize_job(job)

            processed_jobs.append(cleaned_job)
            seen_ids.add(job.job_id)

        except Exception as error:
            print(
                f"Invalid job at index {index}: {error}"
            )

    # Create output directory
    PROCESSED_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save processed data
    with open(PROCESSED_FILE, "w", encoding="utf-8") as file:
        json.dump(
            processed_jobs,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== INGESTION REPORT ==========")
    print(f"Total records: {len(raw_jobs)}")
    print(f"Successfully processed: {len(processed_jobs)}")
    print(f"Rejected/duplicate: {len(raw_jobs) - len(processed_jobs)}")
    print(f"Output: {PROCESSED_FILE}")


if __name__ == "__main__":
    ingest_jobs()