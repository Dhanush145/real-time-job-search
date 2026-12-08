
import numpy as np
import pytest
from app.services.faiss_service import FAISSService


def test_remove_embedding():

    service = FAISSService(dimension=3)

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ],
        dtype=np.float32
    )

    ids = np.array([101, 102], dtype=np.int64)

    service.add_embeddings(embeddings, ids)

    removed = service.remove_embeddings(
        np.array([101], dtype=np.int64)
    )

    assert removed == 1
    assert service.index.ntotal == 1

    results = service.search(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        top_k=5
    )

    assert len(results) == 1
    assert results[0]["vector_id"] == 102


def test_remove_all_embeddings():

    service = FAISSService(dimension=3)

    embeddings = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32
    )

    service.add_embeddings(
        embeddings,
        np.array([101], dtype=np.int64)
    )

    removed = service.remove_embeddings(
        np.array([101], dtype=np.int64)
    )

    assert removed == 1
    assert service.index.ntotal == 0


def test_remove_empty_ids():

    service = FAISSService(dimension=3)

    removed = service.remove_embeddings(
        np.array([], dtype=np.int64)
    )

    assert removed == 0


def test_remove_duplicate_ids():

    service = FAISSService(dimension=3)

    with pytest.raises(ValueError):
        service.remove_embeddings(
            np.array([101, 101], dtype=np.int64)
        )


def test_remove_embedding():

    service = FAISSService(dimension=3)

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ], dtype=np.float32)

    service.add_embeddings(
        embeddings,
        np.array([101, 102], dtype=np.int64)
    )

    removed = service.remove_embeddings(
        np.array([101], dtype=np.int64)
    )

    assert removed == 1
    assert service.index.ntotal == 1


def test_remove_all_embeddings():

    service = FAISSService(dimension=3)

    service.add_embeddings(
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        np.array([101], dtype=np.int64)
    )

    removed = service.remove_embeddings(
        np.array([101], dtype=np.int64)
    )

    assert removed == 1
    assert service.index.ntotal == 0


def test_remove_empty_ids():

    service = FAISSService(dimension=3)

    removed = service.remove_embeddings(
        np.array([], dtype=np.int64)
    )

    assert removed == 0


def test_remove_duplicate_ids():

    service = FAISSService(dimension=3)

    with pytest.raises(ValueError):
        service.remove_embeddings(
            np.array([101, 101], dtype=np.int64)
        )
