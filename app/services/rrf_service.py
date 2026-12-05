from collections import defaultdict


class RRFService:

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(
        self,
        ranked_lists: list[list[dict]],
        top_k: int = 10
    ) -> list[dict]:
        """
        Combine multiple ranked result lists using RRF.

        Each result must contain:
        {
            "job_id": "...",
            "rank": 1,
            "score": ...
        }
        """

        if self.k < 0:
            raise ValueError("RRF constant must be non-negative")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        fused_scores = defaultdict(float)
        original_scores = defaultdict(dict)

        for source_index, results in enumerate(ranked_lists):

            seen_in_source = set()

            for rank, result in enumerate(results, start=1):

                job_id = result["job_id"]

                if job_id in seen_in_source:
                    continue

                seen_in_source.add(job_id)

                fused_scores[job_id] += (
                    1.0 / (self.k + rank)
                )

                original_scores[job_id][source_index] = (
                    result.get("score")
                )

        ranked_jobs = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], item[0])
        )

        output = []

        for job_id, score in ranked_jobs[:top_k]:

            output.append({
                "job_id": job_id,
                "rrf_score": score,
                "source_scores": original_scores[job_id]
            })

        return output