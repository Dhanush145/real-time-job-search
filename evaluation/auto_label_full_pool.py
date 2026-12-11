
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "evaluation" / "candidate_pool_full.json"
OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "candidate_pool_full_ai_labeled.json"
)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"
MAX_RETRIES = 3
TIMEOUT = 180


def save_progress(data):
    """Save atomically so interrupted runs do not corrupt the output."""
    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    temp_path.replace(OUTPUT_PATH)


def build_prompt(query, candidate):
    return f"""
You are evaluating how relevant a job listing is to a user's job search query.

USER QUERY:
{query}

JOB TITLE:
{candidate.get("title") or "Not specified"}

COMPANY:
{candidate.get("company") or "Not specified"}

SKILLS:
{", ".join(candidate.get("skills") or [])}

EXPERIENCE:
{candidate.get("experience_years")}

JOB DESCRIPTION:
{(candidate.get("description") or "")[:6000]}

Assign exactly one relevance score:

0 = Not relevant
1 = Partially relevant
2 = Relevant
3 = Highly relevant

Guidelines:
- Evaluate the actual job responsibilities and requirements.
- Consider the required technical skills, role, and domain.
- Do not assume a skill is required just because it appears in the query.
- Do not reward keyword overlap alone when the role is fundamentally different.
- If the description is missing or insufficient, avoid making unsupported assumptions.
- Be consistent across candidates.

Return valid JSON only, using this schema:
{{
  "relevance": 0,
  "reason": "Brief explanation of the score"
}}
""".strip()


def request_label(query, candidate):
    prompt = build_prompt(query, candidate)

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        }
    }

    body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(
                request,
                timeout=TIMEOUT
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

            content = result["message"]["content"]
            parsed = json.loads(content)

            relevance = int(parsed["relevance"])
            reason = str(parsed["reason"]).strip()

            if relevance not in (0, 1, 2, 3):
                raise ValueError(
                    f"Invalid relevance score: {relevance}"
                )

            if not reason:
                raise ValueError("Empty explanation returned")

            return relevance, reason

        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
            json.JSONDecodeError
        ) as error:
            print(
                f"  Attempt {attempt}/{MAX_RETRIES} failed: {error}"
            )

            if attempt == MAX_RETRIES:
                raise

            time.sleep(2 * attempt)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Resume from an existing output file if available.
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as file:
            saved_data = json.load(file)

        saved_by_query = {
            group["query"]: group
            for group in saved_data
        }

        for group in data:
            saved_group = saved_by_query.get(group["query"])

            if saved_group is None:
                continue

            saved_candidates = {
                candidate["job_id"]: candidate
                for candidate in saved_group["candidates"]
            }

            for candidate in group["candidates"]:
                saved = saved_candidates.get(candidate["job_id"])

                if saved and saved.get("ai_relevance") in (0, 1, 2, 3):
                    candidate["ai_relevance"] = saved["ai_relevance"]
                    candidate["ai_reason"] = saved.get("ai_reason")
                    candidate["label_source"] = saved.get(
                        "label_source", "ollama_qwen2.5:3b"
                    )

    total = sum(
        len(group["candidates"])
        for group in data
    )

    completed = sum(
        candidate.get("ai_relevance") in (0, 1, 2, 3)
        for group in data
        for candidate in group["candidates"]
    )

    failed = 0

    print("=" * 65)
    print("FULL CANDIDATE AI LABELING")
    print("=" * 65)
    print(f"Model: {MODEL}")
    print(f"Total candidates: {total}")
    print(f"Already labeled: {completed}")
    print(f"Remaining: {total - completed}")

    for group_number, group in enumerate(data, start=1):
        query = group["query"]

        print(
            f"\n[{group_number}/{len(data)}] Query: {query}"
        )

        for candidate_number, candidate in enumerate(
            group["candidates"], start=1
        ):
            if candidate.get("ai_relevance") in (0, 1, 2, 3):
                continue

            job_id = candidate["job_id"]

            print(
                f"  [{candidate_number}/"
                f"{len(group['candidates'])}] "
                f"{job_id}: labeling...",
                end=" "
            )

            try:
                relevance, reason = request_label(
                    query,
                    candidate
                )

                candidate["ai_relevance"] = relevance
                candidate["ai_reason"] = reason
                candidate["label_source"] = (
                    "ollama_qwen2.5:3b"
                )

                completed += 1

                print(f"score={relevance}")

            except Exception as error:
                failed += 1
                print(f"FAILED: {error}")

            # Save after every candidate, including failures.
            save_progress(data)

        print(
            f"Query progress: "
            f"{sum(c.get('ai_relevance') in (0, 1, 2, 3) for c in group['candidates'])}"
            f"/{len(group['candidates'])}"
        )

    save_progress(data)

    labeled = sum(
        candidate.get("ai_relevance") in (0, 1, 2, 3)
        for group in data
        for candidate in group["candidates"]
    )

    print("\n" + "=" * 65)
    print("LABELING COMPLETE")
    print("=" * 65)
    print(f"Total candidates: {total}")
    print(f"Successfully labeled: {labeled}")
    print(f"Failed in this run: {failed}")
    print(f"Still unlabeled: {total - labeled}")
    print(f"Output: {OUTPUT_PATH}")

    if total != labeled:
        print(
            "\nRun this command again to retry remaining candidates."
        )


if __name__ == "__main__":
    main()
