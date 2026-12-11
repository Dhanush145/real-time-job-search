
import json
from pathlib import Path

from app.services.hybrid_search import HybridSearchService


BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    BASE_DIR
    / "evaluation"
    / "candidate_pool.json"
)

QUERIES = [
    "Python backend developer with FastAPI PostgreSQL Docker",
    "C++ systems programmer Linux multithreading low latency",
    "Machine learning engineer PyTorch NLP deep learning",
    "Data engineer Spark Kafka ETL data pipelines",
    "Data scientist Python SQL statistics analytics",
    "DevOps engineer Kubernetes Docker AWS CI CD",
    "Frontend developer React TypeScript JavaScript",
    "Full stack developer Python React REST APIs",
]


def main():
    service = HybridSearchService()

    try:
        evaluation_data = []

        for index, query in enumerate(QUERIES, start=1):
            print(f"\n[{index}/{len(QUERIES)}] {query}")

            response = service.search(
                query=query,
                candidate_k=60,
                top_k=10
            )

            candidates = []

            for result in response["results"]:
                candidates.append({
                    "rank": result["rank"],
                    "job_id": result["job_id"],
                    "title": result["title"],
                    "company": result["company"],
                    "location": result["location"],
                    "skills": result["skills"],
                    "experience_years": result["experience_years"],
                    "retrieved_by": result["retrieved_by"],
                    "rrf_score": result["rrf_score"],
                    "rerank_score": result["rerank_score"],
                    "relevance": None
                })

            evaluation_data.append({
                "query": query,
                "candidate_count": len(candidates),
                "candidates": candidates
            })

            print(f"Candidates returned: {len(candidates)}")

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            OUTPUT_PATH,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                evaluation_data,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 55)
        print("CANDIDATE GENERATION COMPLETE")
        print("=" * 55)
        print(f"Queries: {len(evaluation_data)}")
        print(f"Output: {OUTPUT_PATH}")

    finally:
        service.close()


if __name__ == "__main__":
    main()
