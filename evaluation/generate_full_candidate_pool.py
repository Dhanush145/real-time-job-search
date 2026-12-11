
import json
from pathlib import Path

from app.services.hybrid_search import HybridSearchService

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    BASE_DIR / "evaluation" / "candidate_pool_full.json"
)

CANDIDATE_K = 60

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

    evaluation_data = []

    try:
        for query_number, query in enumerate(QUERIES, start=1):

            print(
                f"\n[{query_number}/{len(QUERIES)}] "
                f"Processing: {query}"
            )

            # 1. Generate query embedding.
            query_embedding = (
                service.embedding_service.generate_embedding(query)
            )

            # 2. Retrieve candidates from FAISS.
            semantic_results = service.semantic_retrieval(
                query_embedding=query_embedding,
                top_k=CANDIDATE_K
            )

            # 3. Retrieve candidates from Elasticsearch BM25.
            keyword_results = service.keyword_retrieval(
                query=query,
                top_k=CANDIDATE_K
            )

            # 4. Fuse the retrieval results with RRF.
            fused_results = service.rrf_service.fuse(
                ranked_lists=[
                    semantic_results,
                    keyword_results
                ],
                top_k=CANDIDATE_K
            )

            if not fused_results:
                print("WARNING: No candidates retrieved.")
                continue

            # 5. Attach metadata and prepare candidates.
            candidates = []

            for result in fused_results:
                job_id = result["job_id"]
                job = service.jobs_by_id.get(job_id)

                if job is None:
                    continue

                source_scores = result["source_scores"]

                sources = []

                if 0 in source_scores:
                    sources.append("FAISS")

                if 1 in source_scores:
                    sources.append("BM25")

                candidates.append({
                    "job_id": job_id,
                    "job": job,
                    "rrf_score": result["rrf_score"],
                    "retrieved_by": sources,
                    "source_scores": source_scores
                })

            if not candidates:
                print("WARNING: No valid job metadata found.")
                continue

            # 6. Record RRF ranking.
            rrf_rank_by_id = {
                candidate["job_id"]: rank
                for rank, candidate in enumerate(
                    candidates, start=1
                )
            }

            # 7. Cross-Encoder reranks the exact same candidates.
            cross_encoder_results = service.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=len(candidates)
            )

            cross_encoder_rank_by_id = {
                result["job_id"]: rank
                for rank, result in enumerate(
                    cross_encoder_results, start=1
                )
            }

            cross_encoder_score_by_id = {
                result["job_id"]: result["rerank_score"]
                for result in cross_encoder_results
            }

            # 8. Store one record per candidate.
            candidate_records = []

            for candidate in candidates:
                job = candidate["job"]
                job_id = candidate["job_id"]

                candidate_records.append({
                    "job_id": job_id,
                    "title": job.get("title"),
                    "company": job.get("company"),
                    "location": job.get("location"),
                    "skills": job.get("skills", []),
                    "description": job.get("description", ""),
                    "experience_years": job.get(
                        "experience_years"
                    ),
                    "employment_type": job.get(
                        "employment_type"
                    ),

                    "rrf_rank": rrf_rank_by_id[job_id],
                    "rrf_score": candidate["rrf_score"],

                    "cross_encoder_rank": (
                        cross_encoder_rank_by_id[job_id]
                    ),
                    "cross_encoder_score": (
                        cross_encoder_score_by_id[job_id]
                    ),

                    "retrieved_by": candidate["retrieved_by"],
                    "source_scores": candidate["source_scores"],

                    "ai_relevance": None,
                    "ai_reason": None,
                    "label_source": None
                })

            # Keep records in RRF order for consistent storage.
            candidate_records.sort(
                key=lambda item: item["rrf_rank"]
            )

            evaluation_data.append({
                "query": query,
                "candidate_count": len(candidate_records),
                "candidates": candidate_records
            })

            print(
                f"Retrieved: {len(candidate_records)} candidates"
            )

            print(
                "RRF top 5:",
                [
                    item["job_id"]
                    for item in candidate_records[:5]
                ]
            )

            print(
                "Cross-Encoder top 5:",
                [
                    item["job_id"]
                    for item in sorted(
                        candidate_records,
                        key=lambda item: item["cross_encoder_rank"]
                    )[:5]
                ]
            )

            # Save progress after each query.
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

    finally:
        service.close()

    total_candidates = sum(
        group["candidate_count"]
        for group in evaluation_data
    )

    print("\n" + "=" * 60)
    print("FULL CANDIDATE POOL GENERATED")
    print("=" * 60)
    print(f"Queries: {len(evaluation_data)}")
    print(f"Candidates: {total_candidates}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
