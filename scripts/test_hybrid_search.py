from app.services.hybrid_search import HybridSearchService


def run_hybrid_search(
    query: str,
    top_k: int = 5,
    location: str | None = None
):

    service = HybridSearchService()

    try:

        response = service.search(
            query=query,
            top_k=top_k,
            candidate_k=8,
            location=location
        )

        print("\n========== HYBRID SEARCH RESULTS ==========")

        print(f"Query: {response['query']}")
        print(f"Total results: {response['total_results']}")

        for job in response["results"]:

            print(f"\nRank: {job['rank']}")
            print(f"Job ID: {job['job_id']}")
            print(f"Title: {job['title']}")
            print(f"Company: {job['company']}")
            print(f"Location: {job['location']}")
            print(f"Skills: {', '.join(job['skills'])}")

            print(
                f"RRF Score: {job['rrf_score']:.6f}"
            )

            print(
                f"Retrieved by: {', '.join(job['retrieved_by'])}"
            )
            
            print(
                f"RRF Score: {job['rrf_score']:.6f}"
            )

            print(
                f"Cross-Encoder Score: {job['rerank_score']:.4f}"
            )

            print(
                f"Retrieved by: {', '.join(job['retrieved_by'])}"
            )
            print(f"Ranking method: {response['ranking']}")
            
            print("-" * 50)

    finally:
        service.close()


if __name__ == "__main__":

    run_hybrid_search(
        query="Python machine learning NLP engineer",
        top_k=5
    )