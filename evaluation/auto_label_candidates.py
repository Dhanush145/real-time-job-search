
import json
import os
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "evaluation" / "candidate_pool_enriched.json"
OUTPUT_PATH = BASE_DIR / "evaluation" / "candidate_pool_ai_labeled.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")


def ask_ollama(query: str, candidate: dict) -> dict:
    """Ask the local LLM to judge job relevance."""

    description = candidate.get("description") or ""
    description = description[:6000]

    prompt = f"""
You are an expert job-search relevance evaluator.

Evaluate how relevant the following job is to the user's search query.

SEARCH QUERY:
{query}

JOB TITLE:
{candidate.get("title", "")}

JOB SKILLS:
{candidate.get("skills", [])}

JOB DESCRIPTION:
{description}

Assign exactly one relevance score:

0 = Not relevant.
1 = Partially relevant; only a few requirements match.
2 = Relevant; most important requirements match.
3 = Highly relevant; the role strongly matches the query.

Consider the actual responsibilities, required skills,
technologies and role type.

Do not give a high score merely because a keyword appears.
Do not use the existing search rank or reranker score.

Return valid JSON only, in this format:
{{
    "relevance": 0,
    "reason": "Brief explanation"
}}
"""

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    content = result["message"]["content"]
    judgment = json.loads(content)

    score = judgment.get("relevance")
    reason = judgment.get("reason")

    if not isinstance(score, int) or score not in [0, 1, 2, 3]:
        raise ValueError(f"Invalid relevance score: {score}")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Missing relevance explanation")

    return {
        "relevance": score,
        "reason": reason.strip()
    }


def save_results(data):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        evaluation_data = json.load(file)

    total = sum(
        len(group["candidates"])
        for group in evaluation_data
    )

    completed = 0
    failed = 0

    print(f"Model: {MODEL}")
    print(f"Total candidates: {total}")
    print("Starting AI relevance evaluation...\n")

    # Save a separate output file before processing.
    save_results(evaluation_data)

    for group in evaluation_data:
        query = group["query"]

        print(f"\nQuery: {query}")

        for candidate in group["candidates"]:
            completed += 1

            try:
                judgment = ask_ollama(query, candidate)

                # Preserve the original relevance field.
                candidate["ai_relevance"] = judgment["relevance"]
                candidate["ai_reason"] = judgment["reason"]
                candidate["label_source"] = "ollama_llm"

                print(
                    f"[{completed}/{total}] "
                    f"{candidate['job_id']} | "
                    f"Score: {judgment['relevance']}"
                )

            except Exception as error:
                failed += 1

                candidate["ai_relevance"] = None
                candidate["ai_reason"] = f"Evaluation failed: {error}"
                candidate["label_source"] = "failed"

                print(
                    f"[{completed}/{total}] "
                    f"{candidate['job_id']} | FAILED: {error}"
                )

            # Save after every candidate to preserve progress.
            save_results(evaluation_data)

    print("\n" + "=" * 55)
    print("AI EVALUATION COMPLETED")
    print("=" * 55)
    print(f"Total candidates: {total}")
    print(f"Successful labels: {total - failed}")
    print(f"Failed labels: {failed}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
