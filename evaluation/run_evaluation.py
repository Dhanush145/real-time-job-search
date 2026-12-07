
import json
from pathlib import Path

from app.services.hybrid_search import HybridSearchService
from evaluation.metrics import evaluate_dataset


BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "evaluation" / "evaluation_dataset.json"


def main():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        evaluation_data = json.load(file)

    service = HybridSearchService()

    try:

        evaluated_queries = []

        for item in evaluation_data:

            query = item["query"]

            print(f"\nEvaluating: {query}")

            response = service.search(
                query=query,
                top_k=5,
                candidate_k=8
            )

            retrieved_ids = [
                job["job_id"]
                for job in response["results"]
            ]

            evaluated_queries.append({
                "query": query,
                "retrieved_job_ids": retrieved_ids,
                "relevant_job_ids": item["relevant_job_ids"]
            })

            print("Retrieved:", retrieved_ids)
            print("Relevant:", item["relevant_job_ids"])

        report = evaluate_dataset(
            evaluations=evaluated_queries,
            k=5
        )

        print("\n" + "=" * 60)
        print("JOB SEARCH EVALUATION REPORT")
        print("=" * 60)

        print(f"Queries: {report['query_count']}")
        print(f"Recall@5: {report['mean_recall_at_k']:.4f}")
        print(f"MRR: {report['mean_mrr']:.4f}")
        print(f"NDCG@5: {report['mean_ndcg_at_k']:.4f}")

        print("\nPer-query results:")

        for item in report["per_query"]:

            print(f"\nQuery: {item['query']}")
            print(f"Recall@5: {item['recall_at_k']:.4f}")
            print(f"MRR: {item['mrr']:.4f}")
            print(f"NDCG@5: {item['ndcg_at_k']:.4f}")

        report_path = BASE_DIR / "evaluation" / "evaluation_report.json"

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        print(f"\nReport saved to: {report_path}")

    finally:

        service.close()


if __name__ == "__main__":
    main()
