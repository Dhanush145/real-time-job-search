
import os

ELASTICSEARCH_URL = os.getenv(
    "ELASTICSEARCH_URL",
    "http://localhost:9200"
)

INDEX_NAME = "job_listings"


def get_elasticsearch_client():
    from elasticsearch import Elasticsearch

    client = Elasticsearch(
        ELASTICSEARCH_URL,
        request_timeout=30
    )

    if not client.ping():
        raise ConnectionError(
            f"Cannot connect to Elasticsearch at {ELASTICSEARCH_URL}"
        )

    return client
