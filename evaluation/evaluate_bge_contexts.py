
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "evaluation" / "candidate_pool_full_ai_labeled.json"
OUTPUT = ROOT / "evaluation" / "bge_context_quality_report.json"

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
CONTEXT_LENGTHS = [1024, 2048, 4096]
BATCH_SIZE = 4
RELEVANT_THRESHOLD = 2


def prepare_job_text(job):
    return f"""
Job Title: {job.get('title', '')}
Skills: {', '.join(job.get('skills') or [])}
Description: {job.get('description', '')}
Company: {job.get('company', '')}
Location: {job.get('location', '')}
Experience: {job.get('experience_years', '')}
Employment Type: {job.get('employment_type', '')}
""".strip()


def dcg(relevances):
    gains = np.power(2, np.asarray(relevances)) - 1
    discounts = np.log2(np.arange(2, len(gains) + 2))
    return float(np.sum(gains / discounts))


def evaluate_ranking(candidates, rank_key):
    ranked = sorted(candidates, key=lambda x: x[rank_key])

    labels = [int(x["ai_relevance"]) for x in ranked]
    relevant_total = sum(
        label >= RELEVANT_THRESHOLD for label in labels
    )

    if relevant_total == 0:
        return None

    top5 = labels[:5]
    top10 = labels[:10]

    ideal = sorted(labels, reverse=True)

    rr = 0.0
    for rank, label in enumerate(labels, start=1):
        if label >= RELEVANT_THRESHOLD:
            rr = 1.0 / rank
            break

    return {
        "precision_at_5": sum(
            x >= RELEVANT_THRESHOLD for x in top5
        ) / 5,

        "precision_at_10": sum(
            x >= RELEVANT_THRESHOLD for x in top10
        ) / 10,

        "recall_at_5": sum(
            x >= RELEVANT_THRESHOLD for x in top5
        ) / relevant_total,

        "recall_at_10": sum(
            x >= RELEVANT_THRESHOLD for x in top10
        ) / relevant_total,

        "ndcg_at_5": (
            dcg(top5) / dcg(ideal[:5])
            if dcg(ideal[:5]) else 0.0
        ),

        "ndcg_at_10": (
            dcg(top10) / dcg(ideal[:10])
            if dcg(ideal[:10]) else 0.0
        ),

        "mrr": rr
    }


def aggregate_metrics(per_query):
    keys = [
        "precision_at_5",
        "precision_at_10",
        "recall_at_5",
        "recall_at_10",
        "ndcg_at_5",
        "ndcg_at_10",
        "mrr"
    ]

    return {
        key: round(
            float(np.mean([item[key] for item in per_query])),
            4
        )
        for key in keys
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    with open(INPUT, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    assert len(dataset) == 8, (
        f"Expected 8 queries, found {len(dataset)}"
    )

    total_candidates = sum(
        len(item["candidates"]) for item in dataset
    )

    assert total_candidates == 480, (
        f"Expected 480 candidates, found {total_candidates}"
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Queries:", len(dataset))
    print("Candidates:", total_candidates)

    report = {}

    for context_length in CONTEXT_LENGTHS:
        print(f"\n{'=' * 55}")
        print(f"TESTING BGE: {context_length} TOKENS")
        print(f"{'=' * 55}")

        model = None

        try:
            gc.collect()
            torch.cuda.empty_cache()

            model = CrossEncoder(
                MODEL_NAME,
                max_length=context_length,
                device="cuda",
                model_kwargs={"torch_dtype": torch.float16}
            )

            # Warm-up before timing.
            model.predict(
                [("Python backend developer",
                  "Python FastAPI backend engineer")],
                batch_size=1,
                show_progress_bar=False
            )

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()

            per_query = []

            for query_index, group in enumerate(dataset, start=1):
                query = group["query"]
                candidates = group["candidates"]

                pairs = [
                    (
                        query,
                        prepare_job_text(candidate)
                    )
                    for candidate in candidates
                ]

                scores = model.predict(
                    pairs,
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False
                )

                scores = np.asarray(scores).reshape(-1)

                if len(scores) != len(candidates):
                    raise ValueError("Unexpected score count")

                if not np.all(np.isfinite(scores)):
                    raise ValueError("Invalid BGE scores")

                ranked = []

                for candidate, score in zip(candidates, scores):
                    item = candidate.copy()
                    item["bge_score"] = float(score)
                    ranked.append(item)

                ranked.sort(
                    key=lambda x: (
                        -x["bge_score"],
                        x["job_id"]
                    )
                )

                for rank, item in enumerate(ranked, start=1):
                    item["bge_rank"] = rank

                metrics = evaluate_ranking(
                    ranked,
                    "bge_rank"
                )

                per_query.append(metrics)

                print(
                    f"Query {query_index}/8: "
                    f"{query[:45]} | "
                    f"NDCG@10={metrics['ndcg_at_10']:.4f}"
                )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**3
            )

            report[str(context_length)] = {
                "context_length": context_length,
                "batch_size": BATCH_SIZE,
                "total_candidates": total_candidates,
                "total_inference_seconds": round(elapsed, 3),
                "average_query_seconds": round(elapsed / 8, 3),
                "peak_gpu_memory_gb": round(peak_memory, 3),
                "metrics": aggregate_metrics(per_query),
                "per_query": per_query
            }

            print("\nAggregate metrics:")
            print(json.dumps(
                report[str(context_length)]["metrics"],
                indent=2
            ))

            print("Total inference time:", round(elapsed, 3))
            print("Peak GPU memory:", round(peak_memory, 3), "GB")

        except torch.cuda.OutOfMemoryError:
            print(f"OUT OF MEMORY: {context_length}")

            report[str(context_length)] = {
                "context_length": context_length,
                "status": "OUT OF MEMORY"
            }

        finally:
            if model is not None:
                del model

            gc.collect()
            torch.cuda.empty_cache()

    with open(OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nBenchmark saved:", OUTPUT)


if __name__ == "__main__":
    main()
