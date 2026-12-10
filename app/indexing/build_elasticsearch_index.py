import json
from pathlib import Path

from app.core.elasticsearch_config import get_elasticsearch_client
from app.services.elasticsearch_service import ElasticsearchService


BASE_DIR = Path(__file__).resolve().parents[2]
JOBS_FILE = BASE_DIR / "data" / "processed" / "all_jobs.json"


def build_elasticsearch_index():
    if not JOBS_FILE.exists():
        raise FileNotFoundError(
            f"Unified dataset not found: {JOBS_FILE}. "
            "Run: python -m app.indexing.prepare_all_jobs"
        )

    with JOBS_FILE.open("r", encoding="utf-8") as file:
        jobs = json.load(file)

    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Unified job dataset is empty or invalid")

    job_ids = [job["job_id"] for job in jobs]
    if len(job_ids) != len(set(job_ids)):
        raise ValueError("Duplicate job IDs found in all_jobs.json")

    print(f"Loaded jobs: {len(jobs)}")

    client = get_elasticsearch_client()

    try:
        service = ElasticsearchService(client)

        # IMPORTANT:
        # Check ElasticsearchService.create_index() before running this.
        # Confirm whether it deletes/recreates an existing index or only
        # creates it when absent. This script does not make that behavior
        # destructive or non-destructive by itself.
        service.create_index()

        indexed_count = service.index_jobs(jobs)

        count_response = client.count(index="job_listings")
        actual_count = count_response["count"]

        print("\n========== ELASTICSEARCH REPORT ==========")
        print(f"Dataset jobs: {len(jobs)}")
        print(f"Bulk indexed result: {indexed_count}")
        print(f"Documents currently in index: {actual_count}")
        print("Index name: job_listings")

        if actual_count < len(jobs):
            raise RuntimeError(
                f"Elasticsearch contains {actual_count} documents; "
                f"expected at least {len(jobs)}. "
                "Check create_index() and bulk indexing errors."
            )

    finally:
        client.close()


if __name__ == "__main__":
    build_elasticsearch_index()
