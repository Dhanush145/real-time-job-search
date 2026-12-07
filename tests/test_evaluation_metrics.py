
import pytest

from evaluation.metrics import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
    evaluate_query,
    evaluate_dataset
)


def test_recall_at_k():

    retrieved = ["JOB001", "JOB002", "JOB003"]
    relevant = ["JOB002", "JOB003"]

    assert recall_at_k(retrieved, relevant, 2) == 0.5


def test_reciprocal_rank():

    retrieved = ["JOB001", "JOB002", "JOB003"]
    relevant = ["JOB003"]

    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1 / 3)


def test_reciprocal_rank_no_relevant_result():

    retrieved = ["JOB001", "JOB002"]
    relevant = ["JOB003"]

    assert reciprocal_rank(retrieved, relevant) == 0.0


def test_ndcg_perfect_ranking():

    retrieved = ["JOB001", "JOB002", "JOB003"]
    relevant = ["JOB001", "JOB002"]

    assert ndcg_at_k(retrieved, relevant, 3) == pytest.approx(1.0)


def test_ndcg_imperfect_ranking():

    retrieved = ["JOB003", "JOB001", "JOB002"]
    relevant = ["JOB001", "JOB002"]

    score = ndcg_at_k(retrieved, relevant, 3)

    assert 0 < score < 1


def test_invalid_k():

    with pytest.raises(ValueError):
        recall_at_k(["JOB001"], ["JOB001"], 0)


def test_evaluate_dataset():

    evaluations = [
        {
            "query": "Python developer",
            "retrieved_job_ids": ["JOB001", "JOB002"],
            "relevant_job_ids": ["JOB001"]
        },
        {
            "query": "C++ engineer",
            "retrieved_job_ids": ["JOB003", "JOB004"],
            "relevant_job_ids": ["JOB003"]
        }
    ]

    result = evaluate_dataset(evaluations, k=2)

    assert result["query_count"] == 2
    assert result["mean_recall_at_k"] == 1.0
    assert result["mean_mrr"] == 1.0
    assert result["mean_ndcg_at_k"] == pytest.approx(1.0)


def test_empty_evaluation_dataset():

    with pytest.raises(ValueError):
        evaluate_dataset([], k=5)
