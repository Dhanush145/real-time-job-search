
import math


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_ids[:k])

    relevant_retrieved = len(retrieved.intersection(relevant))

    return relevant_retrieved / len(relevant)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str]
) -> float:

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    for rank, job_id in enumerate(retrieved_ids, start=1):

        if job_id in relevant:
            return 1.0 / rank

    return 0.0


def dcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    relevant = set(relevant_ids)

    score = 0.0

    for rank, job_id in enumerate(retrieved_ids[:k], start=1):

        relevance = 1 if job_id in relevant else 0

        score += relevance / math.log2(rank + 1)

    return score


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int
) -> float:

    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        return 0.0

    actual_dcg = dcg_at_k(
        retrieved_ids,
        relevant_ids,
        k
    )

    ideal_ids = list(dict.fromkeys(relevant_ids))

    ideal_dcg = dcg_at_k(
        ideal_ids,
        relevant_ids,
        k
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def evaluate_query(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5
) -> dict:

    return {
        "recall_at_k": recall_at_k(
            retrieved_ids,
            relevant_ids,
            k
        ),
        "mrr": reciprocal_rank(
            retrieved_ids,
            relevant_ids
        ),
        "ndcg_at_k": ndcg_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )
    }


def evaluate_dataset(
    evaluations: list[dict],
    k: int = 5
) -> dict:

    if not evaluations:
        raise ValueError("Evaluation dataset cannot be empty")

    query_results = []

    for item in evaluations:

        metrics = evaluate_query(
            retrieved_ids=item["retrieved_job_ids"],
            relevant_ids=item["relevant_job_ids"],
            k=k
        )

        query_results.append({
            "query": item["query"],
            **metrics
        })

    count = len(query_results)

    return {
        "k": k,
        "query_count": count,
        "mean_recall_at_k": sum(
            item["recall_at_k"] for item in query_results
        ) / count,
        "mean_mrr": sum(
            item["mrr"] for item in query_results
        ) / count,
        "mean_ndcg_at_k": sum(
            item["ndcg_at_k"] for item in query_results
        ) / count,
        "per_query": query_results
    }
