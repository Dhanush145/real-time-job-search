
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

POOL_PATH = BASE_DIR / "evaluation" / "candidate_pool.json"
JOBS_PATH = BASE_DIR / "data" / "processed" / "all_jobs.json"

def main():
    with open(POOL_PATH, encoding="utf-8") as f:
        candidate_pool = json.load(f)

    with open(JOBS_PATH, encoding="utf-8") as f:
        jobs = json.load(f)

    jobs_by_id = {
        job["job_id"]: job
        for job in jobs
    }

    matched = 0
    missing = []

    for query_group in candidate_pool:
        for candidate in query_group["candidates"]:
            job = jobs_by_id.get(candidate["job_id"])

            if job:
                candidate["description"] = job.get(
                    "description", ""
                )
                matched += 1
            else:
                candidate["description"] = ""
                missing.append(candidate["job_id"])

    output_path = (
        BASE_DIR / "evaluation" /
        "candidate_pool_enriched.json"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            candidate_pool,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"Candidates enriched: {matched}")
    print(f"Missing job records: {len(missing)}")
    print(f"Output: {output_path}")

    if missing:
        print("Missing IDs:", missing)

if __name__ == "__main__":
    main()
