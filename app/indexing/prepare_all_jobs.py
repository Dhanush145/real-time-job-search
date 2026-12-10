
import json
from pathlib import Path

from app.models.job import Job


SYNTHETIC_PATH = Path("data/processed/clean_jobs.json")
REAL_PATH = Path("data/processed/real_jobs.json")
OUTPUT_PATH = Path("data/processed/all_jobs.json")


def load_jobs(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}")

    return data


def prepare_all_jobs():

    print("Loading synthetic jobs...")
    synthetic_jobs = load_jobs(SYNTHETIC_PATH)

    print("Loading real jobs...")
    real_jobs = load_jobs(REAL_PATH)

    combined_jobs = []
    seen_ids = set()

    for source_jobs in (synthetic_jobs, real_jobs):
        for raw_job in source_jobs:

            job = Job.model_validate(raw_job)
            normalized = job.model_dump(mode="json")

            job_id = normalized["job_id"]

            if job_id in seen_ids:
                raise ValueError(
                    f"Duplicate job ID detected: {job_id}"
                )

            seen_ids.add(job_id)
            combined_jobs.append(normalized)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            combined_jobs,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n========== DATASET REPORT ==========")
    print("Synthetic jobs:", len(synthetic_jobs))
    print("Real jobs:", len(real_jobs))
    print("Combined jobs:", len(combined_jobs))
    print("Unique job IDs:", len(seen_ids))
    print("Output:", OUTPUT_PATH)
    print("====================================")

    assert len(combined_jobs) == (
        len(synthetic_jobs) + len(real_jobs)
    )

    print("\nUnified dataset created successfully!")


if __name__ == "__main__":
    prepare_all_jobs()
