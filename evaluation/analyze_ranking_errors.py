
import json
from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    BASE_DIR / "evaluation" / "candidate_pool_full_ai_labeled.json"
)

OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "ranking_error_analysis.json"
)

TOP_K_VALUES = (5, 10)


def ordered(candidates, rank_field):
    return sorted(
        candidates,
        key=lambda item: item[rank_field]
    )


def compact_candidate(candidate):
    return {
        "job_id": candidate["job_id"],
        "title": candidate.get("title"),
        "relevance": candidate["ai_relevance"],
        "rrf_rank": candidate["rrf_rank"],
        "cross_encoder_rank": candidate["cross_encoder_rank"],
        "rank_change": (
            candidate["cross_encoder_rank"]
            - candidate["rrf_rank"]
        ),
        "ai_reason": candidate.get("ai_reason")
    }


def analyze_query(group):
    candidates = group["candidates"]

    rrf = ordered(candidates, "rrf_rank")
    cross_encoder = ordered(candidates, "cross_encoder_rank")

    result = {
        "query": group["query"],
        "candidate_count": len(candidates),
        "relevant_count": sum(
            item["ai_relevance"] >= 2
            for item in candidates
        ),
        "top_k_comparison": {},
        "relevant_rank_movements": {},
        "largest_rank_movements": []
    }

    for k in TOP_K_VALUES:
        rrf_ids = {
            item["job_id"]
            for item in rrf[:k]
        }

        ce_ids = {
            item["job_id"]
            for item in cross_encoder[:k]
        }

        rrf_only = [
            item for item in rrf[:k]
            if item["job_id"] not in ce_ids
        ]

        ce_only = [
            item for item in cross_encoder[:k]
            if item["job_id"] not in rrf_ids
        ]

        result["top_k_comparison"][str(k)] = {
            "rrf_relevant": sum(
                item["ai_relevance"] >= 2
                for item in rrf[:k]
            ),
            "cross_encoder_relevant": sum(
                item["ai_relevance"] >= 2
                for item in cross_encoder[:k]
            ),
            "rrf_only": [
                compact_candidate(item)
                for item in rrf_only
            ],
            "cross_encoder_only": [
                compact_candidate(item)
                for item in ce_only
            ]
        }

    relevant = [
        item for item in candidates
        if item["ai_relevance"] >= 2
    ]

    promoted = [
        item for item in relevant
        if item["cross_encoder_rank"] < item["rrf_rank"]
    ]

    demoted = [
        item for item in relevant
        if item["cross_encoder_rank"] > item["rrf_rank"]
    ]

    unchanged = [
        item for item in relevant
        if item["cross_encoder_rank"] == item["rrf_rank"]
    ]

    result["relevant_rank_movements"] = {
        "promoted_count": len(promoted),
        "demoted_count": len(demoted),
        "unchanged_count": len(unchanged),
        "average_rank_change": (
            mean(
                item["cross_encoder_rank"] - item["rrf_rank"]
                for item in relevant
            )
            if relevant else 0.0
        ),
        "most_promoted": [
            compact_candidate(item)
            for item in sorted(
                promoted,
                key=lambda item: (
                    item["cross_encoder_rank"]
                    - item["rrf_rank"]
                )
            )[:5]
        ],
        "most_demoted": [
            compact_candidate(item)
            for item in sorted(
                demoted,
                key=lambda item: (
                    item["cross_encoder_rank"]
                    - item["rrf_rank"]
                ),
                reverse=True
            )[:5]
        ]
    }

    movements = sorted(
        candidates,
        key=lambda item: abs(
            item["cross_encoder_rank"] - item["rrf_rank"]
        ),
        reverse=True
    )

    result["largest_rank_movements"] = [
        compact_candidate(item)
        for item in movements[:10]
    ]

    return result


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        groups = json.load(file)

    query_results = [
        analyze_query(group)
        for group in groups
    ]

    all_candidates = [
        candidate
        for group in groups
        for candidate in group["candidates"]
    ]

    relevant_candidates = [
        candidate for candidate in all_candidates
        if candidate["ai_relevance"] >= 2
    ]

    promoted = sum(
        candidate["cross_encoder_rank"] < candidate["rrf_rank"]
        for candidate in relevant_candidates
    )

    demoted = sum(
        candidate["cross_encoder_rank"] > candidate["rrf_rank"]
        for candidate in relevant_candidates
    )

    unchanged = sum(
        candidate["cross_encoder_rank"] == candidate["rrf_rank"]
        for candidate in relevant_candidates
    )

    report = {
        "benchmark": {
            "query_count": len(groups),
            "candidate_count": len(all_candidates),
            "relevance_threshold": 2,
            "interpretation": (
                "Positive rank_change means Cross-Encoder demoted "
                "the candidate relative to RRF. Negative means "
                "Cross-Encoder promoted it."
            )
        },
        "aggregate_relevant_movements": {
            "relevant_candidate_count": len(relevant_candidates),
            "promoted_by_cross_encoder": promoted,
            "demoted_by_cross_encoder": demoted,
            "unchanged": unchanged
        },
        "per_query": query_results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("=" * 70)
    print("RRF VS CROSS-ENCODER ERROR ANALYSIS")
    print("=" * 70)

    print(f"Queries: {len(groups)}")
    print(f"Candidates: {len(all_candidates)}")
    print(f"Relevant candidates: {len(relevant_candidates)}")

    print("\nRELEVANT CANDIDATE MOVEMENTS")
    print(f"Promoted by Cross-Encoder: {promoted}")
    print(f"Demoted by Cross-Encoder: {demoted}")
    print(f"Unchanged: {unchanged}")

    for result in query_results:
        print("\n" + "-" * 70)
        print(result["query"])

        for k in TOP_K_VALUES:
            comparison = result["top_k_comparison"][str(k)]

            print(
                f"Top {k}: "
                f"RRF relevant={comparison['rrf_relevant']}, "
                f"Cross-Encoder relevant="
                f"{comparison['cross_encoder_relevant']}"
            )

        movements = result["relevant_rank_movements"]

        print(
            "Relevant candidates: "
            f"promoted={movements['promoted_count']}, "
            f"demoted={movements['demoted_count']}, "
            f"unchanged={movements['unchanged_count']}"
        )

        print("\nMost demoted relevant candidates:")

        for item in movements["most_demoted"][:3]:
            print(
                f"  {item['job_id']} | "
                f"{item['title']} | "
                f"relevance={item['relevance']} | "
                f"RRF={item['rrf_rank']} -> "
                f"CE={item['cross_encoder_rank']}"
            )

    print(f"\nReport saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
