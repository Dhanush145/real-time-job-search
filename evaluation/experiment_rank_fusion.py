
import json
import math
from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    BASE_DIR / "evaluation" / "candidate_pool_full_ai_labeled.json"
)

OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "rank_fusion_experiment.json"
)

# Higher alpha means greater trust in RRF.
ALPHAS = [round(i / 10, 1) for i in range(11)]

RRF_K = 60
RELEVANCE_THRESHOLD = 2
K_VALUES = (5, 10)


def dcg(relevances):
    return sum(
        (2 ** relevance - 1) / math.log2(position + 2)
        for position, relevance in enumerate(relevances)
    )


def calculate_metrics(ranked_candidates, all_candidates, k):
    top_k = ranked_candidates[:k]

    relevant_total = sum(
        item["ai_relevance"] >= RELEVANCE_THRESHOLD
        for item in all_candidates
    )

    relevant_top_k = sum(
        item["ai_relevance"] >= RELEVANCE_THRESHOLD
        for item in top_k
    )

    precision = relevant_top_k / k

    recall = (
        relevant_top_k / relevant_total
        if relevant_total else 0.0
    )

    actual_dcg = dcg([
        item["ai_relevance"]
        for item in top_k
    ])

    ideal_dcg = dcg(
        sorted(
            [
                item["ai_relevance"]
                for item in all_candidates
            ],
            reverse=True
        )[:k]
    )

    ndcg = (
        actual_dcg / ideal_dcg
        if ideal_dcg else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "relevant_in_top_k": relevant_top_k,
        "total_relevant": relevant_total
    }


def reciprocal_rank(ranked_candidates):
    for rank, candidate in enumerate(
        ranked_candidates,
        start=1
    ):
        if candidate["ai_relevance"] >= RELEVANCE_THRESHOLD:
            return 1 / rank

    return 0.0


def rank_with_fusion(candidates, alpha):
    """
    Combine RRF and Cross-Encoder rankings using
    weighted reciprocal-rank fusion.

    Both ranking inputs contain the same candidate set.
    """

    ranked = []

    for candidate in candidates:
        rrf_score = 1 / (
            RRF_K + candidate["rrf_rank"]
        )

        ce_score = 1 / (
            RRF_K + candidate["cross_encoder_rank"]
        )

        fusion_score = (
            alpha * rrf_score
            + (1 - alpha) * ce_score
        )

        ranked.append({
            **candidate,
            "fusion_score": fusion_score
        })

    return sorted(
        ranked,
        key=lambda item: (
            item["fusion_score"],
            -item["rrf_rank"]
        ),
        reverse=True
    )


def evaluate_method(groups, alpha):
    per_query = []

    for group in groups:
        candidates = group["candidates"]

        ranked = rank_with_fusion(
            candidates,
            alpha
        )

        query_result = {
            "query": group["query"],
            "metrics": {}
        }

        for k in K_VALUES:
            query_result["metrics"][f"@{k}"] = (
                calculate_metrics(
                    ranked,
                    candidates,
                    k
                )
            )

        query_result["metrics"]["MRR"] = (
            reciprocal_rank(ranked)
        )

        per_query.append(query_result)

    aggregate = {}

    for k in K_VALUES:
        key = f"@{k}"

        aggregate[key] = {
            metric: mean(
                result["metrics"][key][metric]
                for result in per_query
            )
            for metric in (
                "precision",
                "recall",
                "ndcg"
            )
        }

    aggregate["MRR"] = mean(
        result["metrics"]["MRR"]
        for result in per_query
    )

    return {
        "alpha": alpha,
        "rrf_weight": alpha,
        "cross_encoder_weight": round(1 - alpha, 1),
        "aggregate": aggregate,
        "per_query": per_query
    }


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        groups = json.load(file)

    if not groups:
        raise ValueError("No benchmark queries found.")

    for group in groups:
        candidates = group["candidates"]

        if len(candidates) != group["candidate_count"]:
            raise ValueError(
                f"Candidate count mismatch: {group['query']}"
            )

        if any(
            candidate.get("ai_relevance") not in (0, 1, 2, 3)
            for candidate in candidates
        ):
            raise ValueError(
                f"Missing relevance labels: {group['query']}"
            )

    results = [
        evaluate_method(groups, alpha)
        for alpha in ALPHAS
    ]

    report = {
        "experiment": (
            "Weighted reciprocal-rank fusion "
            "of RRF and Cross-Encoder rankings"
        ),
        "query_count": len(groups),
        "candidate_count": sum(
            len(group["candidates"])
            for group in groups
        ),
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "rrf_constant": RRF_K,
        "alpha_definition": (
            "alpha is the RRF weight; 1-alpha is "
            "the Cross-Encoder weight"
        ),
        "results": results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("=" * 95)
    print("WEIGHTED RRF + CROSS-ENCODER EXPERIMENT")
    print("=" * 95)

    print(
        f"{'RRF':>6} {'CE':>6} "
        f"{'P@5':>9} {'NDCG@5':>9} "
        f"{'P@10':>9} {'NDCG@10':>10} {'MRR':>9}"
    )

    for result in results:
        aggregate = result["aggregate"]

        print(
            f"{result['rrf_weight']:>6.1f} "
            f"{result['cross_encoder_weight']:>6.1f} "
            f"{aggregate['@5']['precision']:>9.4f} "
            f"{aggregate['@5']['ndcg']:>9.4f} "
            f"{aggregate['@10']['precision']:>9.4f} "
            f"{aggregate['@10']['ndcg']:>10.4f} "
            f"{aggregate['MRR']:>9.4f}"
        )

    best_ndcg = max(
        results,
        key=lambda result: result["aggregate"]["@10"]["ndcg"]
    )

    best_precision = max(
        results,
        key=lambda result: result["aggregate"]["@10"]["precision"]
    )

    print("\nBEST BY NDCG@10")
    print(
        f"RRF weight: {best_ndcg['rrf_weight']:.1f}, "
        f"CE weight: {best_ndcg['cross_encoder_weight']:.1f}, "
        f"NDCG@10: "
        f"{best_ndcg['aggregate']['@10']['ndcg']:.4f}"
    )

    print("\nBEST BY PRECISION@10")
    print(
        f"RRF weight: {best_precision['rrf_weight']:.1f}, "
        f"CE weight: {best_precision['cross_encoder_weight']:.1f}, "
        f"Precision@10: "
        f"{best_precision['aggregate']['@10']['precision']:.4f}"
    )

    print(f"\nReport saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
