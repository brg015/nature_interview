import numpy as np
import pandas as pd
import pytest

from practice.search.service import SearchService


class FakeEmbeddingService:
    def encode(self, texts: list[str]) -> list[list[float]]:
        assert texts == ["query text"]
        return [[1.0, 0.0]]


def test_search_by_text_returns_highest_scoring_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "abstract": ["alpha", "beta", "gamma"],
        }
    )
    document_vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    monkeypatch.setattr("practice.search.service.cache_exists", lambda model_name: True)
    monkeypatch.setattr(
        "practice.search.service.load_cache",
        lambda model_name: (metadata, document_vectors),
    )
    monkeypatch.setattr(
        "practice.search.service.EmbeddingService",
        lambda model_name: FakeEmbeddingService(),
    )

    service = SearchService()
    results = service.search_by_text("query text", top_k=2)

    assert [result.id for result in results] == [1, 2]
    assert results[0].score >= results[1].score


def test_similar_by_id_raises_for_unknown_id(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = pd.DataFrame(
        {
            "id": [1],
            "abstract": ["alpha"],
        }
    )
    document_vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr("practice.search.service.cache_exists", lambda model_name: True)
    monkeypatch.setattr(
        "practice.search.service.load_cache",
        lambda model_name: (metadata, document_vectors),
    )
    monkeypatch.setattr(
        "practice.search.service.EmbeddingService",
        lambda model_name: FakeEmbeddingService(),
    )

    service = SearchService()

    with pytest.raises(ValueError, match="Unknown paper id"):
        service.similar_by_id(999)
