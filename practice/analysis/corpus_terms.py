import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from practice.config import ANALYSIS_OUTPUT_ROOT, CORPUS_TERM_COUNT, DATA_PATH, EMBEDDING_MODEL_NAME
from practice.data.loader import iter_abstracts

XMATH_PATTERN = re.compile(r"@xmath\d+")
MULTISPACE_PATTERN = re.compile(r"\s+")


def _analysis_dir() -> Path:
    return ANALYSIS_OUTPUT_ROOT / EMBEDDING_MODEL_NAME.replace("/", "__")


def _clean_text(text: str) -> str:
    cleaned = XMATH_PATTERN.sub(" ", text)
    cleaned = MULTISPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def main() -> None:
    records = iter_abstracts(DATA_PATH)
    texts = [_clean_text(record.abstract) for record in records]

    vectorizer = CountVectorizer(
        stop_words="english",
        binary=True,
        ngram_range=(1, 1),
        min_df=2,
    )
    matrix = vectorizer.fit_transform(texts)
    document_counts = matrix.sum(axis=0).A1
    feature_names = vectorizer.get_feature_names_out()
    total_documents = len(records)
    ranked = document_counts.argsort()[::-1]

    terms = []
    for index in ranked[:CORPUS_TERM_COUNT]:
        count = int(document_counts[index])
        share = count / total_documents
        terms.append(
            {
                "term": feature_names[index],
                "document_count": count,
                "document_share": share,
            }
        )

    output_dir = _analysis_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "corpus_terms.json"
    output_path.write_text(json.dumps(terms, indent=2), encoding="utf-8")

    print(f"Saved corpus term coverage to: {output_path}")
    print()
    print("Most represented terms across abstracts:")
    for item in terms:
        print(
            f"- {item['term']}: {item['document_count']} papers "
            f"({item['document_share']:.1%})"
        )


if __name__ == "__main__":
    main()
