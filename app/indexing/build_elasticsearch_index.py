import json
from pathlib import Path

from app.core.elasticsearch_config import get_elasticsearch_client
from app.services.elasticsearch_service import ElasticsearchService


BASE_DIR = Path(__file__).resolve().parents[2]

JOBS_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "clean_jobs.json"
)


def build_elasticsearch_index():

    with open(JOBS_FILE, "r", encoding="utf-8") as file:
        jobs = json.load(file)

    print(f"Loaded {len(jobs)} jobs")

    client = get_elasticsearch_client()

    service = ElasticsearchService(client)

    # Create index
    service.create_index()

    # Insert job records
    indexed_count = service.index_jobs(jobs)

    print("\n========== ELASTICSEARCH REPORT ==========")

    print(f"Total jobs: {len(jobs)}")
    print(f"Indexed jobs: {indexed_count}")
    print("Index name: job_listings")

    client.close()


if __name__ == "__main__":
    build_elasticsearch_index()