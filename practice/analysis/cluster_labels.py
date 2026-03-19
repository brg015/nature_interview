import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from practice.config import ANALYSIS_OUTPUT_ROOT, CLUSTER_LABEL_COUNT, EMBEDDING_MODEL_NAME

XMATH_PATTERN = re.compile(r"@xmath\d+")
MULTISPACE_PATTERN = re.compile(r"\s+")


def _analysis_dir() -> Path:
    return ANALYSIS_OUTPUT_ROOT / EMBEDDING_MODEL_NAME.replace("/", "__")


def _clean_text(text: str) -> str:
    cleaned = XMATH_PATTERN.sub(" ", text)
    cleaned = MULTISPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def _top_terms_for_cluster(
    vectorizer: TfidfVectorizer,
    matrix,
    assignments: pd.DataFrame,
    cluster_id: int,
    label_count: int,
) -> list[dict]:
    mask = assignments["cluster_id"] == cluster_id
    cluster_rows = matrix[mask.to_numpy()]
    mean_scores = cluster_rows.mean(axis=0)
    scores = mean_scores.A1
    feature_names = vectorizer.get_feature_names_out()
    ranked = scores.argsort()[::-1]

    labels: list[dict] = []
    for index in ranked:
        term = feature_names[index]
        if not term.strip():
            continue
        labels.append(
            {
                "term": term,
                "score": float(scores[index]),
            }
        )
        if len(labels) == label_count:
            break

    return labels


def main() -> None:
    analysis_dir = _analysis_dir()
    assignments_path = analysis_dir / "cluster_assignments.csv"

    if not assignments_path.exists():
        raise FileNotFoundError(
            "Clustering results not found. Run `python -m practice.analysis.clustering` first."
        )

    assignments = pd.read_csv(assignments_path)
    cleaned_texts = assignments["abstract"].astype(str).map(_clean_text)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        min_df=2,
    )
    matrix = vectorizer.fit_transform(cleaned_texts)

    cluster_labels = []
    for cluster_id in sorted(assignments["cluster_id"].unique()):
        cluster_rows = assignments[assignments["cluster_id"] == cluster_id]
        labels = _top_terms_for_cluster(
            vectorizer=vectorizer,
            matrix=matrix,
            assignments=assignments,
            cluster_id=int(cluster_id),
            label_count=CLUSTER_LABEL_COUNT,
        )
        cluster_labels.append(
            {
                "cluster_id": int(cluster_id),
                "size": int(len(cluster_rows)),
                "labels": labels,
            }
        )

    output_path = analysis_dir / "cluster_labels.json"
    output_path.write_text(json.dumps(cluster_labels, indent=2), encoding="utf-8")

    print(f"Saved cluster labels to: {output_path}")
    print()
    print("Cluster labels:")
    for item in cluster_labels:
        labels_text = ", ".join(f"{label['term']} ({label['score']:.4f})" for label in item["labels"])
        print(f"- cluster={item['cluster_id']} size={item['size']} labels={labels_text}")


if __name__ == "__main__":
    main()
