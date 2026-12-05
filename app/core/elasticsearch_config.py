from elasticsearch import Elasticsearch


ELASTICSEARCH_URL = "http://localhost:9200"

INDEX_NAME = "job_listings"


def get_elasticsearch_client():

    client = Elasticsearch(
        ELASTICSEARCH_URL,
        request_timeout=30
    )

    if not client.ping():
        raise ConnectionError(
            "Could not connect to Elasticsearch"
        )

    return client