from app.core.elasticsearch_config import get_elasticsearch_client
from app.services.elasticsearch_service import ElasticsearchService


def run_search(
    query: str,
    top_k: int = 5,
    location: str | None = None
):

    client = get_elasticsearch_client()

    service = ElasticsearchService(client)

    try:
        results = service.search_jobs(
            query=query,
            top_k=top_k,
            location=location
        )

        print("\n========== BM25 SEARCH RESULTS ==========")
        print(f"Query: {query}\n")

        for rank, job in enumerate(results, start=1):

            print(f"Rank: {rank}")
            print(f"Job ID: {job['job_id']}")
            print(f"Title: {job['title']}")
            print(f"Company: {job['company']}")
            print(f"Location: {job['location']}")
            print(f"Skills: {', '.join(job['skills'])}")
            print(f"BM25 Score: {job['score']:.4f}")
            print("-" * 45)

    finally:
        client.close()


if __name__ == "__main__":

    run_search(
    query="Python machine learning",
    top_k=5,
    location="Bengaluru"
)