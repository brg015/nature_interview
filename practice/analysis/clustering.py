import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores",
    category=UserWarning,
)

from sklearn.cluster import KMeans

from practice.build_embedding_cache import build_embedding_cache
from practice.config import (
    ANALYSIS_OUTPUT_ROOT,
    CLUSTER_COUNT,
    CLUSTER_SAMPLE_COUNT,
    EMBEDDING_MODEL_NAME,
    OUTLIER_COUNT,
)
from practice.embeddings.cache import load_cache


def _preview(text: str, limit: int = 140) -> str:
    compact = " ".join(text.split())
    return compact[:limit] + ("..." if len(compact) > limit else "")


def _cluster_examples(
    metadata,
    vectors: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    sample_count: int,
) -> list[dict]:
    results: list[dict] = []

    for cluster_id in range(len(centers)):
        indices = np.where(labels == cluster_id)[0]
        cluster_vectors = vectors[indices]
        center = centers[cluster_id]
        scores = cluster_vectors @ center
        ranked_local = indices[np.argsort(scores)[::-1]]
        examples = [
            {
                "id": int(metadata.iloc[index]["id"]),
                "text": _preview(str(metadata.iloc[index]["abstract"])),
            }
            for index in ranked_local[:sample_count]
        ]
        results.append(
            {
                "cluster_id": cluster_id,
                "size": int(len(indices)),
                "examples": examples,
            }
        )

    return sorted(results, key=lambda item: item["size"], reverse=True)


def _outliers(metadata, vectors: np.ndarray, count: int) -> list[dict]:
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, 0.0)
    mean_similarity = similarity.sum(axis=1) / (len(vectors) - 1)
    nearest_neighbor_similarity = similarity.max(axis=1)
    ranked = np.argsort(mean_similarity)

    return [
        {
            "id": int(metadata.iloc[index]["id"]),
            "mean_similarity": float(mean_similarity[index]),
            "nearest_neighbor_similarity": float(nearest_neighbor_similarity[index]),
            "text": _preview(str(metadata.iloc[index]["abstract"])),
        }
        for index in ranked[:count]
    ]


def _cluster_similarity_summary(labels: np.ndarray, vectors: np.ndarray) -> dict:
    similarity = vectors @ vectors.T
    diagonal_mask = ~np.eye(len(vectors), dtype=bool)
    within_values: list[np.ndarray] = []
    between_values: list[np.ndarray] = []

    for cluster_id in np.unique(labels):
        cluster_mask = labels == cluster_id
        within_mask = np.outer(cluster_mask, cluster_mask) & diagonal_mask
        between_mask = np.outer(cluster_mask, ~cluster_mask)

        within_chunk = similarity[within_mask]
        between_chunk = similarity[between_mask]

        if within_chunk.size:
            within_values.append(within_chunk)
        if between_chunk.size:
            between_values.append(between_chunk)

    within_all = np.concatenate(within_values) if within_values else np.array([], dtype=np.float32)
    between_all = np.concatenate(between_values) if between_values else np.array([], dtype=np.float32)

    return {
        "within_cluster_mean": float(within_all.mean()) if within_all.size else 0.0,
        "within_cluster_std": float(within_all.std()) if within_all.size else 0.0,
        "between_cluster_mean": float(between_all.mean()) if between_all.size else 0.0,
        "between_cluster_std": float(between_all.std()) if between_all.size else 0.0,
        "mean_gap": float(within_all.mean() - between_all.mean())
        if within_all.size and between_all.size
        else 0.0,
    }


def _save_outputs(
    metadata: pd.DataFrame,
    labels: np.ndarray,
    clusters: list[dict],
    outliers: list[dict],
    similarity_summary: dict,
) -> Path:
    output_dir = ANALYSIS_OUTPUT_ROOT / EMBEDDING_MODEL_NAME.replace("/", "__")
    output_dir.mkdir(parents=True, exist_ok=True)

    assignments = metadata.copy()
    assignments["cluster_id"] = labels
    assignments.to_csv(output_dir / "cluster_assignments.csv", index=False)

    (output_dir / "cluster_examples.json").write_text(
        json.dumps(clusters, indent=2),
        encoding="utf-8",
    )
    (output_dir / "outliers.json").write_text(
        json.dumps(outliers, indent=2),
        encoding="utf-8",
    )
    (output_dir / "similarity_summary.json").write_text(
        json.dumps(similarity_summary, indent=2),
        encoding="utf-8",
    )
    return output_dir


def main() -> None:
    build_embedding_cache(model_name=EMBEDDING_MODEL_NAME)
    metadata, vectors = load_cache(EMBEDDING_MODEL_NAME)

    kmeans = KMeans(n_clusters=CLUSTER_COUNT, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(vectors)
    clusters = _cluster_examples(
        metadata=metadata,
        vectors=vectors,
        labels=labels,
        centers=kmeans.cluster_centers_,
        sample_count=CLUSTER_SAMPLE_COUNT,
    )
    outliers = _outliers(metadata=metadata, vectors=vectors, count=OUTLIER_COUNT)
    similarity_summary = _cluster_similarity_summary(labels=labels, vectors=vectors)
    output_dir = _save_outputs(
        metadata=metadata,
        labels=labels,
        clusters=clusters,
        outliers=outliers,
        similarity_summary=similarity_summary,
    )

    print(f"Model: {EMBEDDING_MODEL_NAME}")
    print(f"Documents: {len(metadata)}")
    print(f"Embedding dimension: {vectors.shape[1]}")
    print(f"Cluster count: {CLUSTER_COUNT}")
    print(f"Saved analysis to: {output_dir}")
    print()
    print("Similarity summary:")
    print(
        f"- within-cluster mean={similarity_summary['within_cluster_mean']:.4f} "
        f"std={similarity_summary['within_cluster_std']:.4f}"
    )
    print(
        f"- between-cluster mean={similarity_summary['between_cluster_mean']:.4f} "
        f"std={similarity_summary['between_cluster_std']:.4f}"
    )
    print(f"- mean gap={similarity_summary['mean_gap']:.4f}")
    print()
    print("Clusters:")
    for cluster in clusters:
        print(f"- cluster={cluster['cluster_id']} size={cluster['size']}")
        for example in cluster["examples"]:
            print(f"  id={example['id']} text={example['text']}")

    print()
    print("Outliers by lowest mean similarity:")
    for item in outliers:
        print(
            f"- id={item['id']} mean={item['mean_similarity']:.4f} "
            f"nearest={item['nearest_neighbor_similarity']:.4f} text={item['text']}"
        )


if __name__ == "__main__":
    main()
