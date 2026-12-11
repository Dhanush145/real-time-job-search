
import json
import math
from pathlib import Path
from collections import Counter
from statistics import mean

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    BASE_DIR / "evaluation" / "candidate_pool_full_ai_labeled.json"
)

OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "full_pool_evaluation_report.json"
)

RANKINGS = {
    "RRF": "rrf_rank",
    "Cross-Encoder": "cross_encoder_rank"
}

K_VALUES = (5, 10)


def dcg(relevances):
    """Graded Discounted Cumulative Gain."""
    return sum(
        (2 ** relevance - 1) / math.log2(position + 2)
        for position, relevance in enumerate(relevances)
    )


def evaluate_ranking(candidates, rank_field, k):
    ordered = sorted(
        candidates,
        key=lambda candidate: candidate[rank_field]
    )

    relevance = [
        candidate["ai_relevance"]
        for candidate in ordered
    ]

    relevant_count = sum(
        score >= 2 for score in relevance
    )

    top_k = ordered[:k]

    relevant_in_top_k = sum(
        candidate["ai_relevance"] >= 2
        for candidate in top_k
    )

    precision = relevant_in_top_k / k

    recall = (
        relevant_in_top_k / relevant_count
        if relevant_count else 0.0
    )

    actual_dcg = dcg([
        candidate["ai_relevance"]
        for candidate in top_k
    ])

    ideal_relevance = sorted(
        relevance,
        reverse=True
    )[:k]

    ideal_dcg = dcg(ideal_relevance)

    ndcg = (
        actual_dcg / ideal_dcg
        if ideal_dcg else 0.0
    )

    first_relevant_rank = next(
        (
            position
            for position, candidate in enumerate(
                ordered, start=1
            )
            if candidate["ai_relevance"] >= 2
        ),
        None
    )

    reciprocal_rank = (
        1 / first_relevant_rank
        if first_relevant_rank else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "mrr": reciprocal_rank,
        "relevant_in_top_k": relevant_in_top_k,
        "total_relevant": relevant_count
    }


def validate_data(groups):
    if not groups:
        raise ValueError("No evaluation queries found.")

    for group in groups:
        candidates = group.get("candidates", [])

        if len(candidates) != group.get("candidate_count"):
            raise ValueError(
                f"Candidate count mismatch: {group['query']}"
            )

        ids = [candidate["job_id"] for candidate in candidates]

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Duplicate job IDs in query: {group['query']}"
            )

        for rank_field in RANKINGS.values():
            ranks = sorted(
                candidate[rank_field]
                for candidate in candidates
            )

            expected = list(range(1, len(candidates) + 1))

            if ranks != expected:
                raise ValueError(
                    f"Invalid ranking field {rank_field} "
                    f"for query: {group['query']}"
                )

        for candidate in candidates:
            score = candidate.get("ai_relevance")

            if score not in (0, 1, 2, 3):
                raise ValueError(
                    f"Missing or invalid AI label: "
                    f"{candidate['job_id']}"
                )


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        groups = json.load(file)

    validate_data(groups)

    all_candidates = [
        candidate
        for group in groups
        for candidate in group["candidates"]
    ]

    score_distribution = Counter(
        candidate["ai_relevance"]
        for candidate in all_candidates
    )

    report = {
        "benchmark": {
            "query_count": len(groups),
            "candidate_count": len(all_candidates),
            "relevance_threshold": 2,
            "label_source": "AI-generated Ollama judgments",
            "evaluation_scope": (
                "Ranking within each query's retrieved candidate pool"
            ),
            "score_distribution": {
                str(score): score_distribution.get(score, 0)
                for score in range(4)
            }
        },
        "aggregate": {},
        "per_query": {}
    }

    for method, rank_field in RANKINGS.items():
        method_results = {}

        for k in K_VALUES:
            query_metrics = [
                evaluate_ranking(
                    group["candidates"],
                    rank_field,
                    k
                )
                for group in groups
            ]

            method_results[f"@{k}"] = {
                metric: mean(
                    result[metric]
                    for result in query_metrics
                )
                for metric in (
                    "precision",
                    "recall",
                    "ndcg"
                )
            }

        # MRR is calculated over the complete candidate pool.
        mrr_values = []

        for group in groups:
            ordered = sorted(
                group["candidates"],
                key=lambda candidate: candidate[rank_field]
            )

            first_relevant = next(
                (
                    position
                    for position, candidate in enumerate(
                        ordered, start=1
                    )
                    if candidate["ai_relevance"] >= 2
                ),
                None
            )

            mrr_values.append(
                1 / first_relevant
                if first_relevant else 0.0
            )

        method_results["MRR"] = mean(mrr_values)

        report["aggregate"][method] = method_results

    for group in groups:
        query_report = {
            "candidate_count": len(group["candidates"]),
            "relevant_count": sum(
                candidate["ai_relevance"] >= 2
                for candidate in group["candidates"]
            ),
            "methods": {}
        }

        for method, rank_field in RANKINGS.items():
            query_report["methods"][method] = {
                f"@{k}": evaluate_ranking(
                    group["candidates"],
                    rank_field,
                    k
                )
                for k in K_VALUES
            }

        report["per_query"][group["query"]] = query_report

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("=" * 70)
    print("FULL CANDIDATE RANKING EVALUATION")
    print("=" * 70)

    print(f"Queries: {len(groups)}")
    print(f"Candidates: {len(all_candidates)}")
    print(f"Score distribution: {dict(score_distribution)}")

    print("\nAGGREGATE RESULTS")
    print("-" * 70)

    for method, results in report["aggregate"].items():
        print(f"\n{method}")

        for k in K_VALUES:
            values = results[f"@{k}"]

            print(
                f"  @{k}: "
                f"Precision={values['precision']:.4f}, "
                f"Recall={values['recall']:.4f}, "
                f"NDCG={values['ndcg']:.4f}"
            )

        print(f"  MRR={results['MRR']:.4f}")

    print(f"\nReport saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
