
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    BASE_DIR / "evaluation" / "rank_fusion_experiment.json"
)

ALPHA_TO_COMPARE = 0.7
BASELINE_ALPHA = 1.0


def find_result(results, alpha):
    for result in results:
        if abs(result["alpha"] - alpha) < 1e-9:
            return result

    raise ValueError(f"Alpha {alpha} not found in experiment.")


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        report = json.load(file)

    results = report["results"]

    fusion = find_result(results, ALPHA_TO_COMPARE)
    baseline = find_result(results, BASELINE_ALPHA)

    fusion_queries = {
        item["query"]: item
        for item in fusion["per_query"]
    }

    baseline_queries = {
        item["query"]: item
        for item in baseline["per_query"]
    }

    if fusion_queries.keys() != baseline_queries.keys():
        raise ValueError("Query sets do not match.")

    print("=" * 105)
    print("PER-QUERY FUSION STABILITY ANALYSIS")
    print("=" * 105)

    print(
        f"{'Query':<58}"
        f"{'RRF NDCG@10':>13}"
        f"{'70/30 NDCG@10':>15}"
        f"{'Change':>11}"
    )

    ndcg_deltas = []
    precision_deltas = []

    for query, fusion_result in fusion_queries.items():
        baseline_result = baseline_queries[query]

        baseline_ndcg = (
            baseline_result["metrics"]["@10"]["ndcg"]
        )

        fusion_ndcg = (
            fusion_result["metrics"]["@10"]["ndcg"]
        )

        baseline_precision = (
            baseline_result["metrics"]["@10"]["precision"]
        )

        fusion_precision = (
            fusion_result["metrics"]["@10"]["precision"]
        )

        ndcg_delta = fusion_ndcg - baseline_ndcg
        precision_delta = fusion_precision - baseline_precision

        ndcg_deltas.append(ndcg_delta)
        precision_deltas.append(precision_delta)

        print(
            f"{query[:56]:<58}"
            f"{baseline_ndcg:>13.4f}"
            f"{fusion_ndcg:>15.4f}"
            f"{ndcg_delta:>+11.4f}"
        )

    wins = sum(delta > 1e-9 for delta in ndcg_deltas)
    losses = sum(delta < -1e-9 for delta in ndcg_deltas)
    ties = len(ndcg_deltas) - wins - losses

    print("\n" + "-" * 105)
    print("SUMMARY")
    print("-" * 105)

    print(f"Queries improved by fusion: {wins}")
    print(f"Queries degraded by fusion: {losses}")
    print(f"Queries unchanged: {ties}")

    print(
        f"Mean NDCG@10 change: "
        f"{sum(ndcg_deltas) / len(ndcg_deltas):+.4f}"
    )

    print(
        f"Mean Precision@10 change: "
        f"{sum(precision_deltas) / len(precision_deltas):+.4f}"
    )

    print(
        f"Worst NDCG@10 change: "
        f"{min(ndcg_deltas):+.4f}"
    )

    print(
        f"Best NDCG@10 change: "
        f"{max(ndcg_deltas):+.4f}"
    )

    print("\n" + "-" * 105)
    print("DECISION")
    print("-" * 105)

    if wins > losses and min(ndcg_deltas) >= -0.05:
        print(
            "70/30 fusion looks promising on this benchmark. "
            "Proceed to independent validation."
        )
    else:
        print(
            "Fusion has query-level regressions. "
            "Inspect affected categories before production integration."
        )

    print(
        "\nCaution: this is the same benchmark used to select alpha=0.7. "
        "It is not independent validation."
    )


if __name__ == "__main__":
    main()
