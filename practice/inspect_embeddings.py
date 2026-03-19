from sklearn.metrics.pairwise import cosine_similarity

from practice.config import DATA_PATH, EMBEDDING_MODEL_NAME
from practice.data.loader import iter_abstracts
from practice.embeddings.service import EmbeddingService

INSPECTION_QUERY_INDEX = 0
INSPECTION_SAMPLE_SIZE = 8

def _preview(text: str, limit: int = 140) -> str:
    compact = " ".join(text.split())
    return compact[:limit] + ("..." if len(compact) > limit else "")


def main() -> None:
    records = iter_abstracts(DATA_PATH)[:INSPECTION_SAMPLE_SIZE]
    texts = [record.abstract for record in records]

    try:
        service = EmbeddingService()
    except Exception as exc:
        print("Failed to load the embedding model.")
        print("This usually means the model has not been downloaded yet.")
        print("Model:", EMBEDDING_MODEL_NAME)
        print("Run this again from your own shell with internet access so Hugging Face can cache the model locally.")
        print(f"Underlying error: {exc}")
        return

    embeddings = service.encode(texts)

    query_record = records[INSPECTION_QUERY_INDEX]
    scores = cosine_similarity([embeddings[INSPECTION_QUERY_INDEX]], embeddings)[0]
    ranked = sorted(
        zip(records, scores, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )

    print(f"Model: {service.model_name}")
    print(f"Device: {service.device}")
    print(f"Batch size: {service.batch_size}")
    print(f"Local files only: {service.local_files_only}")
    print(f"Sample size: {len(records)}")
    print(f"Embedding dimension: {len(embeddings[0])}")
    print()
    print(f"Query id: {query_record.id}")
    print(f"Query preview: {_preview(query_record.abstract)}")
    print()
    print("Top matches:")
    for record, score in ranked[:5]:
        print(f"- id={record.id} score={score:.4f} text={_preview(record.abstract)}")


if __name__ == "__main__":
    main()
