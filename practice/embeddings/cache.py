import json
from pathlib import Path

import numpy as np
import pandas as pd

from practice.config import EMBEDDING_CACHE_ROOT
from practice.schemas import ArxivAbstract


def model_cache_dir(model_name: str) -> Path:
    safe_name = model_name.replace("/", "__")
    return EMBEDDING_CACHE_ROOT / safe_name


def cache_exists(model_name: str) -> bool:
    cache_dir = model_cache_dir(model_name)
    return (cache_dir / "vectors.npy").exists() and (cache_dir / "metadata.pkl").exists()


def save_cache(model_name: str, records: list[ArxivAbstract], embeddings: list[list[float]]) -> Path:
    cache_dir = model_cache_dir(model_name)
    cache_dir.mkdir(parents=True, exist_ok=True)

    vectors = np.asarray(embeddings, dtype=np.float32)
    metadata = pd.DataFrame(
        {
            "id": [record.id for record in records],
            "abstract": [record.abstract for record in records],
        }
    )

    np.save(cache_dir / "vectors.npy", vectors)
    metadata.to_pickle(cache_dir / "metadata.pkl")

    summary = {
        "model_name": model_name,
        "rows": len(records),
        "embedding_dim": int(vectors.shape[1]) if len(vectors.shape) == 2 else 0,
    }
    (cache_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return cache_dir


def load_cache(model_name: str) -> tuple[pd.DataFrame, np.ndarray]:
    cache_dir = model_cache_dir(model_name)
    metadata = pd.read_pickle(cache_dir / "metadata.pkl")
    vectors = np.load(cache_dir / "vectors.npy")
    return metadata, vectors
