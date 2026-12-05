from unittest.mock import MagicMock

from app.services.elasticsearch_service import ElasticsearchService


def test_search_returns_ranked_jobs():

    client = MagicMock()

    client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_score": 8.5,
                    "_source": {
                        "job_id": "JOB001",
                        "title": "Python Backend Developer",
                        "company": "TechNova",
                        "location": "Bengaluru",
                        "skills": ["python", "fastapi"],
                        "experience_years": 2
                    }
                }
            ]
        }
    }

    service = ElasticsearchService(client)

    results = service.search_jobs(
        query="Python FastAPI",
        top_k=5
    )

    assert len(results) == 1
    assert results[0]["job_id"] == "JOB001"
    assert results[0]["score"] == 8.5


def test_location_filter():

    client = MagicMock()

    client.search.return_value = {
        "hits": {
            "hits": []
        }
    }

    service = ElasticsearchService(client)

    service.search_jobs(
        query="Python developer",
        location="Bengaluru"
    )

    request = client.search.call_args.kwargs["body"]

    filters = request["query"]["bool"]["filter"]

    assert {"term": {"location": "Bengaluru"}} in filters