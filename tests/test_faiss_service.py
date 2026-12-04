import numpy as np
import pytest

from app.services.faiss_service import FAISSService


def test_add_and_search():

    service = FAISSService(dimension=3)

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    ids = np.array([101, 102, 103], dtype=np.int64)

    service.add_embeddings(embeddings, ids)

    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    results = service.search(query, top_k=2)

    assert results[0]["vector_id"] == 101
    assert results[0]["score"] == pytest.approx(1.0)


def test_dimension_mismatch():

    service = FAISSService(dimension=3)

    embeddings = np.array([
        [1.0, 0.0]
    ], dtype=np.float32)

    ids = np.array([101], dtype=np.int64)

    with pytest.raises(ValueError):
        service.add_embeddings(embeddings, ids)


def test_empty_index():

    service = FAISSService(dimension=3)

    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    results = service.search(query)

    assert results == []