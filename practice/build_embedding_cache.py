from practice.config import DATA_PATH
from practice.data.loader import iter_abstracts
from practice.embeddings.cache import cache_exists, model_cache_dir, save_cache
from practice.embeddings.service import EmbeddingService


def build_embedding_cache(model_name: str | None = None) -> tuple[str, bool]:
    if model_name is not None and cache_exists(model_name):
        return str(model_cache_dir(model_name)), False

    if model_name is None:
        service = EmbeddingService()
    else:
        service = EmbeddingService(model_name=model_name)

    if cache_exists(service.model_name):
        return str(model_cache_dir(service.model_name)), False

    records = iter_abstracts(DATA_PATH)
    texts = [record.abstract for record in records]

    embeddings = service.encode(texts)
    cache_dir = save_cache(service.model_name, records, embeddings)
    return str(cache_dir), True


def main() -> None:
    cache_dir, built = build_embedding_cache()

    if built:
        print("Built embedding cache")
    else:
        print("Embedding cache already exists")
    print(f"Cache dir: {cache_dir}")


if __name__ == "__main__":
    main()
