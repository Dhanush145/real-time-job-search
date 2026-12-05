from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from app.core.elasticsearch_config import INDEX_NAME


class ElasticsearchService:

    def __init__(self, client: Elasticsearch):
        self.client = client

    def create_index(self):

        if self.client.indices.exists(index=INDEX_NAME):
            print(f"Index already exists: {INDEX_NAME}")
            return

        mapping = {
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "similarity": {
                    "custom_bm25": {
                        "type": "BM25",
                        "k1": 1.2,
                        "b": 0.75
                    }
                }
            },
            "mappings": {
                "properties": {
                    "job_id": {
                        "type": "keyword"
                    },
                    "title": {
                        "type": "text",
                        "similarity": "custom_bm25",
                        "fields": {
                            "keyword": {
                                "type": "keyword"
                            }
                        }
                    },
                    "company": {
                        "type": "keyword"
                    },
                    "description": {
                        "type": "text",
                        "similarity": "custom_bm25"
                    },
                    "skills": {
                        "type": "text",
                        "similarity": "custom_bm25",
                        "fields": {
                            "keyword": {
                                "type": "keyword"
                            }
                        }
                    },
                    "location": {
                        "type": "keyword"
                    },
                    "experience_years": {
                        "type": "integer"
                    },
                    "employment_type": {
                        "type": "keyword"
                    },
                    "salary_min": {
                        "type": "float"
                    },
                    "salary_max": {
                        "type": "float"
                    }
                }
            }
        }

        self.client.indices.create(
            index=INDEX_NAME,
            body=mapping
        )

        print(f"Created Elasticsearch index: {INDEX_NAME}")

    def index_jobs(self, jobs: list[dict]):

        actions = []

        for job in jobs:

            actions.append({
                "_index": INDEX_NAME,
                "_id": job["job_id"],
                "_source": job
            })

        if not actions:
            return 0

        success, errors = bulk(
            self.client,
            actions,
            raise_on_error=False
        )

        if errors:
            raise RuntimeError(
                f"Some jobs failed to index: {errors[:3]}"
            )

        self.client.indices.refresh(index=INDEX_NAME)

        print(f"Successfully indexed {success} jobs")

        return success

    def search_jobs(
        self,
        query: str,
        top_k: int = 5,
        location: str | None = None,
        min_experience: int | None = None
    ):

        filters = []

        if location:
            filters.append({
                "term": {
                    "location": location
                }
            })

        if min_experience is not None:
            filters.append({
                "range": {
                    "experience_years": {
                        "gte": min_experience
                    }
                }
            })

        search_body = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": [
                                    "title^4",
                                    "skills^3",
                                    "description",
                                    "company"
                                ],
                                "type": "best_fields",
                                "operator": "or"
                            }
                        }
                    ],
                    "filter": filters
                }
            }
        }

        response = self.client.search(
            index=INDEX_NAME,
            body=search_body
        )

        results = []

        for hit in response["hits"]["hits"]:

            job = hit["_source"]

            results.append({
                "job_id": job["job_id"],
                "title": job["title"],
                "company": job["company"],
                "location": job["location"],
                "skills": job["skills"],
                "experience_years": job["experience_years"],
                "score": hit["_score"]
            })

        return results

    def delete_job(self, job_id: str):

        response = self.client.delete(
            index=INDEX_NAME,
            id=job_id,
            ignore=[404]
        )

        return response