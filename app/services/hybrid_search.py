
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FAISSService
from app.services.elasticsearch_service import ElasticsearchService
from app.services.rrf_service import RRFService
from app.services.reranker import CrossEncoderReranker

from app.core.elasticsearch_config import get_elasticsearch_client


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
INDEX_DIR = BASE_DIR / "data" / "faiss"


class HybridSearchService:

    def __init__(self):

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

        # --------------------------------------------------
        # 1. Validate input
        # --------------------------------------------------

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Search limits must be positive")

        if top_k > candidate_k:
            raise ValueError(
                "top_k cannot be greater than candidate_k"
            )

        query = query.strip()

        # --------------------------------------------------
        # 2. Generate query embedding
        # --------------------------------------------------

        query_embedding = (
            self.embedding_service.generate_embedding(query)
        )

        # --------------------------------------------------
        # 3. Run FAISS and BM25 concurrently
        # --------------------------------------------------

        with ThreadPoolExecutor(max_workers=2) as executor:

            semantic_future = executor.submit(
                self.semantic_retrieval,
                query_embedding,
                candidate_k,
                location
            )

            keyword_future = executor.submit(
                self.keyword_retrieval,
                query,
                candidate_k,
                location
            )

            semantic_results = semantic_future.result()
            keyword_results = keyword_future.result()

        # --------------------------------------------------
        # 4. Reciprocal Rank Fusion
        # --------------------------------------------------

        fused_results = self.rrf_service.fuse(
            ranked_lists=[
                semantic_results,
                keyword_results
            ],
            top_k=candidate_k
        )

        # --------------------------------------------------
        # 5. Attach complete job metadata
        # --------------------------------------------------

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

        # --------------------------------------------------
        # 6. Cross-Encoder reranking
        # --------------------------------------------------

        reranked_results = self.reranker.rerank(
            query=query,
            candidates=candidates,
            top_k=top_k
        )

        # --------------------------------------------------
        # 7. Build API response
        # --------------------------------------------------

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

        return {

            "query": query,

            "total_results": len(final_results),

            "retrieval": [
                "FAISS",
                "BM25"
            ],

            "ranking": "Cross-Encoder",

            "results": final_results
        }

    # ======================================================
    # RESOURCE CLEANUP
    # ======================================================

    def close(self):

        if hasattr(self, "es_client") and self.es_client:
            self.es_client.close()
