
import json
from pathlib import Path
from collections import Counter

from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
JOBS_FILE = ROOT / "data" / "processed" / "all_jobs.json"

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 512

QUERY = (
    "Python backend developer with FastAPI "
    "PostgreSQL and Docker experience"
)


def prepare_job_text(job):
    return f"""
Job Title: {job.get('title', '')}
Company: {job.get('company', '')}
Skills: {', '.join(job.get('skills') or [])}
Description: {job.get('description', '')}
Location: {job.get('location', '')}
Experience: {job.get('experience_years', '')} years
Employment Type: {job.get('employment_type', '')}
""".strip()


def main():
    with open(JOBS_FILE, "r", encoding="utf-8") as file:
        jobs = json.load(file)

    print(f"Loading model: {MODEL_NAME}")
    model = CrossEncoder(MODEL_NAME)

    tokenizer = model.tokenizer
    model_limit = getattr(model, "max_length", None)

    if model_limit is None:
        model_limit = MAX_LENGTH

    print(f"Configured model max length: {model_limit}")
    print(f"Total jobs: {len(jobs)}")

    token_counts = []
    truncated = []
    buckets = Counter()

    for job in jobs:
        job_text = prepare_job_text(job)

        encoded = tokenizer(
            QUERY,
            job_text,
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(encoded["input_ids"])
        token_counts.append(token_count)

        if token_count > model_limit:
            truncated.append({
                "job_id": job.get("job_id"),
                "title": job.get("title"),
                "tokens": token_count,
                "description_chars": len(
                    job.get("description") or ""
                )
            })

        if token_count <= 256:
            buckets["0-256"] += 1
        elif token_count <= 512:
            buckets["257-512"] += 1
        elif token_count <= 1024:
            buckets["513-1024"] += 1
        else:
            buckets["1025+"] += 1

    print("\nTOKEN LENGTH REPORT")
    print("-------------------")
    print(f"Minimum: {min(token_counts)}")
    print(f"Maximum: {max(token_counts)}")
    print(f"Average: {sum(token_counts) / len(token_counts):.2f}")

    print("\nToken buckets:")
    for bucket, count in buckets.items():
        print(f"{bucket}: {count}")

    print(f"\nPotentially truncated jobs: {len(truncated)}")
    print(
        "Truncation percentage: "
        f"{len(truncated) / len(jobs) * 100:.2f}%"
    )

    print("\n10 longest job inputs:")
    for item in sorted(
        truncated,
        key=lambda x: x["tokens"],
        reverse=True
    )[:10]:
        print(item)


if __name__ == "__main__":
    main()
