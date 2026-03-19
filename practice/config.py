from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "arxiv_abstracts.jsonl"

# Small, fast sentence embedding model.
# Good default for semantic search demos and interview-sized exercises.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Use CPU by default so the project runs on most laptops without extra setup.
EMBEDDING_DEVICE = "cpu"

# Batch size trades throughput against memory use.
# 32 is conservative for a small local workload.
EMBEDDING_BATCH_SIZE = 32

# Allow the first run to download the model, then rely on the local Hugging Face cache.
EMBEDDING_LOCAL_FILES_ONLY = False

EMBEDDING_CACHE_ROOT = ROOT_DIR / "data" / "embeddings"
ANALYSIS_OUTPUT_ROOT = ROOT_DIR / "data" / "analysis"
DEFAULT_TOP_K = 5
CLUSTER_COUNT = 8
CLUSTER_SAMPLE_COUNT = 3
CLUSTER_LABEL_COUNT = 8
OUTLIER_COUNT = 10
CORPUS_TERM_COUNT = 25
