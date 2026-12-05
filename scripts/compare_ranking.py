from app.services.hybrid_search import HybridSearchService


def compare_search():

    service = HybridSearchService()

    try:

        query = "Python machine learning NLP engineer"

        response = service.search(
            query=query,
            top_k=5,
            candidate_k=8
        )

        print("\n========== RERANKED RESULTS ==========")

        for result in response["results"]:

            print(
                f"{result['rank']}. {result['title']}"
            )

            print(
                f"RRF: {result['rrf_score']:.6f}"
            )

            print(
                f"Cross-Encoder: {result['rerank_score']:.4f}"
            )

            print("-" * 40)

    finally:
        service.close()


if __name__ == "__main__":
    compare_search()