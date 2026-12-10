import numpy as np

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        print(f"Loading reranker: {model_name}")

        self.model = CrossEncoder(model_name)

        print("Cross-Encoder loaded successfully")

    @staticmethod
    def prepare_job_text(job: dict) -> str:

        return f"""
        Job Title: {job['title']}
        Company: {job['company']}
        Skills: {', '.join(job['skills'])}
        Description: {job['description']}
        Location: {job['location']}
        Experience: {job['experience_years']} years
        Employment Type: {job['employment_type']}
        """.strip()

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []

        pairs = [
            (
                query,
                self.prepare_job_text(candidate["job"])
            )
            for candidate in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(candidates):
            raise ValueError("Reranker returned an unexpected score count")

        if not np.all(np.isfinite(scores)):
            raise ValueError("Reranker returned invalid scores")

        reranked = []

        for candidate, score in zip(candidates, scores):

            result = candidate.copy()

            result["rerank_score"] = float(score)

            reranked.append(result)

        reranked.sort(
            key=lambda item: (
                -item["rerank_score"],
                item["job"]["job_id"]
            )
        )

        return reranked[:top_k]
    
    
    
    def warm_up(self):
        """Run one inference during startup to initialize the reranker."""

        self.model.predict(
            [
                (
                    "Python machine learning engineer",
                    "Python engineer with machine learning and NLP experience"
                )
            ],
            batch_size=1,
            show_progress_bar=False
        )

        print("Cross-Encoder warm-up completed.")
