
import json
from pathlib import Path
from statistics import mean

from app.services.hybrid_search import HybridSearchService
from evaluation.evaluate_ai_labels import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    reciprocal_rank,
)

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    BASE_DIR / "evaluation" / "candidate_pool_ai_labeled.json"
)

OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "ranking_comparison_report.json"
)

CANDIDATE_K = 60
K_VALUES = [5, 10]


def calculate_metrics(relevances):
    metrics = {}

    for k in K_VALUES:
        metrics[f"precision@{k}"] = precision_at_k(
            relevances, k
        )
        metrics[f"recall@{k}"] = recall_at_k(
            relevances, k
        )
        metrics[f"ndcg@{k}"] = ndcg_at_k(
            relevances, k
        )

    metrics["mrr"] = reciprocal_rank(relevances)

    return metrics


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        evaluation_data = json.load(file)

    service = HybridSearchService()

    all_results = []

    try:
        for query_number, group in enumerate(
            evaluation_data, start=1
        ):
            query = group["query"]
            labeled_candidates = group["candidates"]

            print(
                f"\n[{query_number}/{len(evaluation_data)}] "
                f"Evaluating: {query}"
            )

            relevance_by_id = {}

            for candidate in labeled_candidates:
                score = candidate.get("ai_relevance")

                if not isinstance(score, int) or score not in [0, 1, 2, 3]:
                    raise ValueError(
                        f"Invalid label for {candidate['job_id']}"
                    )

                relevance_by_id[candidate["job_id"]] = score

            labeled_ids = set(relevance_by_id)

            # 1. Generate query embedding.
            query_embedding = (
                service.embedding_service.generate_embedding(query)
            )

            # 2. Retrieve semantic and keyword candidates.
            semantic_results = service.semantic_retrieval(
                query_embedding=query_embedding,
                top_k=CANDIDATE_K
            )

            keyword_results = service.keyword_retrieval(
                query=query,
                top_k=CANDIDATE_K
            )

            # 3. Reconstruct RRF ranking.
            fused_results = service.rrf_service.fuse(
                ranked_lists=[
                    semantic_results,
                    keyword_results
                ],
                top_k=CANDIDATE_K
            )

            fused_by_id = {
                result["job_id"]: result
                for result in fused_results
            }

            # Only compare jobs that have existing relevance labels.
            missing_ids = labeled_ids - set(fused_by_id)

            if missing_ids:
                raise RuntimeError(
                    f"Some labeled jobs were not retrieved for query "
                    f"'{query}': {sorted(missing_ids)}. "
                    "Check whether the index or dataset changed."
                )

            # RRF order restricted to the same labeled candidate set.
            rrf_order = [
                result["job_id"]
                for result in fused_results
                if result["job_id"] in labeled_ids
            ]

            # 4. Build the same candidate set for Cross-Encoder.
            reranker_candidates = []

            for job_id in labeled_ids:
                job = service.jobs_by_id.get(job_id)

                if job is None:
                    raise RuntimeError(
                        f"Job metadata missing: {job_id}"
                    )

                fused = fused_by_id[job_id]

                sources = []

                if 0 in fused["source_scores"]:
                    sources.append("FAISS")

                if 1 in fused["source_scores"]:
                    sources.append("BM25")

                reranker_candidates.append({
                    "job_id": job_id,
                    "job": job,
                    "rrf_score": fused["rrf_score"],
                    "source_scores": fused["source_scores"],
                    "retrieved_by": sources
                })

            # 5. Rerank the exact same labeled candidate set.
            cross_encoder_results = service.reranker.rerank(
                query=query,
                candidates=reranker_candidates,
                top_k=len(reranker_candidates)
            )

            cross_encoder_order = [
                result["job_id"]
                for result in cross_encoder_results
            ]

            # 6. Calculate metrics for both rankings.
            rrf_relevances = [
                relevance_by_id[job_id]
                for job_id in rrf_order
            ]

            cross_encoder_relevances = [
                relevance_by_id[job_id]
                for job_id in cross_encoder_order
            ]

            rrf_metrics = calculate_metrics(rrf_relevances)

            cross_encoder_metrics = calculate_metrics(
                cross_encoder_relevances
            )

            # 7. Calculate average absolute rank movement.
            rrf_ranks = {
                job_id: rank
                for rank, job_id in enumerate(rrf_order, start=1)
            }

            ce_ranks = {
                job_id: rank
                for rank, job_id in enumerate(
                    cross_encoder_order, start=1
                )
            }

            average_rank_movement = mean(
                abs(rrf_ranks[job_id] - ce_ranks[job_id])
                for job_id in labeled_ids
            )

            all_results.append({
                "query": query,
                "candidate_count": len(labeled_ids),
                "rrf_metrics": rrf_metrics,
                "cross_encoder_metrics": cross_encoder_metrics,
                "average_absolute_rank_movement": (
                    average_rank_movement
                ),
                "rankings": {
                    "rrf": rrf_order,
                    "cross_encoder": cross_encoder_order
                }
            })

            print("\nRRF:")
            for metric, value in rrf_metrics.items():
                print(f"  {metric}: {value:.4f}")

            print("\nCross-Encoder:")
            for metric, value in cross_encoder_metrics.items():
                print(f"  {metric}: {value:.4f}")

            print(
                f"\nAverage rank movement: "
                f"{average_rank_movement:.2f}"
            )

        # 8. Aggregate metrics across all queries.
        metric_names = list(
            all_results[0]["rrf_metrics"].keys()
        )

        averages = {
            "rrf": {},
            "cross_encoder": {},
            "improvement": {}
        }

        for metric in metric_names:
            rrf_average = mean(
                result["rrf_metrics"][metric]
                for result in all_results
            )

            ce_average = mean(
                result["cross_encoder_metrics"][metric]
                for result in all_results
            )

            averages["rrf"][metric] = rrf_average
            averages["cross_encoder"][metric] = ce_average
            averages["improvement"][metric] = (
                ce_average - rrf_average
            )

        report = {
            "evaluation_type": "RRF vs Cross-Encoder ranking comparison",
            "label_source": "Ollama qwen2.5:3b",
            "candidate_pool_size_per_query": 10,
            "retrieval_candidate_k": CANDIDATE_K,
            "query_count": len(all_results),
            "averages": averages,
            "per_query_results": all_results,
            "limitations": [
                "Relevance judgments are LLM-generated and not necessarily human verified.",
                "Comparison is restricted to the same labeled top-10 candidate set.",
                "Metrics measure ranking quality within that candidate set, not retrieval recall across the entire corpus.",
                "The RRF ordering is reconstructed using the current retrieval indexes."
            ]
        }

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
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 65)
        print("RRF VS CROSS-ENCODER COMPARISON")
        print("=" * 65)

        print(
            f"\n{'METRIC':<18}"
            f"{'RRF':>12}"
            f"{'CROSS-ENCODER':>18}"
            f"{'CHANGE':>12}"
        )

        print("-" * 65)

        for metric in metric_names:
            print(
                f"{metric.upper():<18}"
                f"{averages['rrf'][metric]:>12.4f}"
                f"{averages['cross_encoder'][metric]:>18.4f}"
                f"{averages['improvement'][metric]:>12.4f}"
            )

        print("\nReport saved:")
        print(OUTPUT_PATH)

    finally:
        service.close()


if __name__ == "__main__":
    main()
