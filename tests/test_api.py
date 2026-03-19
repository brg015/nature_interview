from fastapi.testclient import TestClient

from practice.schemas import SearchResult


class FakeSearchService:
    def __init__(self) -> None:
        self.model_name = "fake-model"
        self.metadata = [{"id": 1}, {"id": 2}]

    def search_by_text(self, query: str, top_k: int = 5) -> list[SearchResult]:
        assert query == "graph embeddings"
        assert top_k == 2
        return [
            SearchResult(id=11, abstract="first result", score=0.91),
            SearchResult(id=12, abstract="second result", score=0.74),
        ]


def test_search_endpoint_returns_ranked_results(monkeypatch) -> None:
    monkeypatch.setattr("practice.api.app.SearchService", FakeSearchService)

    from practice.api.app import app

    with TestClient(app) as client:
        response = client.post(
            "/search",
            json={"query": "graph embeddings", "top_k": 2},
        )

    assert response.status_code == 200
    assert response.json() == [
        {"id": 11, "abstract": "first result", "score": 0.91},
        {"id": 12, "abstract": "second result", "score": 0.74},
    ]
