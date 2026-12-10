
import json

import time
import logging

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FAISSService
from app.services.elasticsearch_service import ElasticsearchService
from app.services.rrf_service import RRFService
from app.services.reranker import CrossEncoderReranker

from app.core.elasticsearch_config import get_elasticsearch_client

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
INDEX_DIR = BASE_DIR / "data" / "faiss"


class HybridSearchService:

    def __init__(self):
        
        self.reranker = CrossEncoderReranker()
        
        # --------------------------------------------------
        # 1. Initialize embedding model
        # --------------------------------------------------

        self.embedding_service = EmbeddingService()

        # --------------------------------------------------
        # 2. Initialize FAISS vector search
        # --------------------------------------------------

        self.faiss_service = FAISSService(
            self.embedding_service.dimension
        )

        self.faiss_service.load_index(
            str(INDEX_DIR / "job_search.index")
        )

        # Load vector ID -> job ID mapping
        with open(
            INDEX_DIR / "vector_mapping.json",
            "r",
            encoding="utf-8"
        ) as file:

            self.vector_mapping = json.load(file)

        # --------------------------------------------------
        # 3. Load job metadata
        # --------------------------------------------------

        with open(
            DATA_DIR / "clean_jobs.json",
            "r",
            encoding="utf-8"
        ) as file:

            jobs = json.load(file)

        self.jobs_by_id = {
            job["job_id"]: job
            for job in jobs
        }

        # --------------------------------------------------
        # 4. Initialize Elasticsearch BM25
        # --------------------------------------------------

        self.es_client = get_elasticsearch_client()

        self.elasticsearch_service = ElasticsearchService(
            self.es_client
        )

        # --------------------------------------------------
        # 5. Initialize Reciprocal Rank Fusion
        # --------------------------------------------------

        self.rrf_service = RRFService(k=60)

        # --------------------------------------------------
        # 6. Initialize Cross-Encoder reranker
        # --------------------------------------------------

        self.reranker = CrossEncoderReranker()

        # --------------------------------------------------
        # 7. Warm up inference models
        # --------------------------------------------------

        logger.info("Warming up inference models...")

        self.embedding_service.warm_up()
        self.reranker.warm_up()

        logger.info("All inference models are ready.")
        
    # ======================================================
    # SEMANTIC RETRIEVAL
    # ======================================================

    def semantic_retrieval(
        self,
        query_embedding,
        top_k: int,
        location: str | None = None
    ):

        results = self.faiss_service.search(
            query_embedding,
            top_k
        )

        ranked_results = []

        for result in results:

            vector_id = str(result["vector_id"])

            job_id = self.vector_mapping.get(vector_id)

            if job_id is None:
                continue

            job = self.jobs_by_id.get(job_id)

            if job is None:
                continue

            # Apply common metadata filtering
            if location:
                if job["location"].strip().lower() != location.strip().lower():
                    continue

            ranked_results.append({
                "job_id": job_id,
                "score": float(result["score"])
            })

        return ranked_results

    # ======================================================
    # KEYWORD RETRIEVAL
    # ======================================================

    def keyword_retrieval(
        self,
        query: str,
        top_k: int,
        location: str | None = None
    ):

        results = self.elasticsearch_service.search_jobs(
            query=query,
            top_k=top_k,
            location=location
        )

        return [
            {
                "job_id": result["job_id"],
                "score": float(result["score"])
            }
            for result in results
            if result["job_id"] in self.jobs_by_id
        ]

    # ======================================================
    # HYBRID SEARCH + RRF + RERANKING
    # ======================================================


    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 20,
        location: str | None = None
    ):
        total_start = time.perf_counter()
        timings = {}

        # 1. Validate input
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Search limits must be positive")

        if top_k > candidate_k:
            raise ValueError(
                "top_k cannot be greater than candidate_k"
            )

        query = query.strip()

        # 2. Generate query embedding
        stage_start = time.perf_counter()

        query_embedding = (
            self.embedding_service.generate_embedding(query)
        )

        timings["embedding_ms"] = (
            time.perf_counter() - stage_start
        ) * 1000

        # 3. Run FAISS and BM25 concurrently
        def timed_semantic_search():
            start = time.perf_counter()

            result = self.semantic_retrieval(
                query_embedding,
                candidate_k,
                location
            )

            timings["faiss_ms"] = (
                time.perf_counter() - start
            ) * 1000

            return result

        def timed_keyword_search():
            start = time.perf_counter()

            result = self.keyword_retrieval(
                query,
                candidate_k,
                location
            )

            timings["bm25_ms"] = (
                time.perf_counter() - start
            ) * 1000

            return result

        parallel_start = time.perf_counter()

        with ThreadPoolExecutor(max_workers=2) as executor:

            semantic_future = executor.submit(
                timed_semantic_search
            )

            keyword_future = executor.submit(
                timed_keyword_search
            )

            semantic_results = semantic_future.result()
            keyword_results = keyword_future.result()

        timings["parallel_retrieval_ms"] = (
            time.perf_counter() - parallel_start
        ) * 1000

        # 4. Reciprocal Rank Fusion
        stage_start = time.perf_counter()

        fused_results = self.rrf_service.fuse(
            ranked_lists=[
                semantic_results,
                keyword_results
            ],
            top_k=candidate_k
        )

        timings["rrf_ms"] = (
            time.perf_counter() - stage_start
        ) * 1000

        # 5. Attach job metadata
        stage_start = time.perf_counter()

        candidates = []

        for result in fused_results:

            job_id = result["job_id"]
            job = self.jobs_by_id.get(job_id)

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

        timings["metadata_ms"] = (
            time.perf_counter() - stage_start
        ) * 1000

        # 6. Cross-Encoder reranking
        stage_start = time.perf_counter()

        reranked_results = self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=top_k
        )

        timings["reranking_ms"] = (
            time.perf_counter() - stage_start
        ) * 1000

        # 7. Build response
        stage_start = time.perf_counter()

        final_results = []

        for rank, result in enumerate(
            reranked_results,
            start=1
        ):

            job = result["job"]

            final_results.append({
                "rank": rank,
                "job_id": result["job_id"],
                "title": job["title"],
                "company": job["company"],
                "location": job["location"],
                "skills": job["skills"],
                "experience_years": job["experience_years"],
                "employment_type": job["employment_type"],
                "rrf_score": result["rrf_score"],
                "rerank_score": result["rerank_score"],
                "retrieved_by": result["retrieved_by"],
                "source_scores": result["source_scores"]
            })

        response = {
            "query": query,
            "total_results": len(final_results),
            "retrieval": ["FAISS", "BM25"],
            "ranking": "Cross-Encoder",
            "results": final_results
        }

        timings["response_build_ms"] = (
            time.perf_counter() - stage_start
        ) * 1000

        timings["total_ms"] = (
            time.perf_counter() - total_start
        ) * 1000

        # 8. Log performance metrics
        logger.info(
            "SEARCH_PROFILE query=%r timings_ms=%s",
            query,
            {
                key: round(value, 3)
                for key, value in timings.items()
            }
        )

        return response


    # ======================================================
    # RESOURCE CLEANUP
    # ======================================================

    def close(self):

        if hasattr(self, "es_client") and self.es_client:
            self.es_client.close()
