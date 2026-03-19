import numpy as np

from practice.build_embedding_cache import build_embedding_cache
from practice.config import DEFAULT_TOP_K, EMBEDDING_MODEL_NAME
from practice.embeddings.cache import cache_exists, load_cache
from practice.embeddings.service import EmbeddingService
from practice.schemas import SearchResult


class SearchService:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME, auto_build_cache: bool = True) -> None:
        if not cache_exists(model_name):
            if auto_build_cache:
                build_embedding_cache(model_name=model_name)
            else:
                raise FileNotFoundError(
                    "Embedding cache not found. Run `python -m practice.build_embedding_cache` first."
                )

        self.model_name = model_name
        self.metadata, self.document_vectors = load_cache(model_name)
        self.embedding_service = EmbeddingService(model_name=model_name)

    def search_by_text(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        query_vector = np.asarray(self.embedding_service.encode([query])[0], dtype=np.float32)
        scores = self.document_vectors @ query_vector
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self._result_for_index(index, float(scores[index])) for index in top_indices]

    def similar_by_id(self, paper_id: int, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        matches = self.metadata.index[self.metadata["id"] == paper_id].tolist()
        if not matches:
            raise ValueError(f"Unknown paper id: {paper_id}")

        query_index = matches[0]
        query_vector = self.document_vectors[query_index]
        scores = self.document_vectors @ query_vector
        top_indices = np.argsort(scores)[::-1]

        results: list[SearchResult] = []
        for index in top_indices:
            if int(index) == query_index:
                continue
            results.append(self._result_for_index(int(index), float(scores[index])))
            if len(results) == top_k:
                break

        return results

    def _result_for_index(self, index: int, score: float) -> SearchResult:
        row = self.metadata.iloc[index]
        return SearchResult(
            id=int(row["id"]),
            abstract=str(row["abstract"]),
            score=score,
        )
