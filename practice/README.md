# Practice Project

This folder is a small rehearsal project for the interview.

The goal is to keep a clean structure while building the solution in steps:

1. Load and validate the JSONL dataset
2. Build embeddings for abstracts
3. Compute cosine similarity for search
4. Expose the search through FastAPI
5. Containerize it

## Structure

- `practice/config.py`: paths and configuration
- `practice/data/`: dataset loading
- `practice/embeddings/`: embedding model and cache logic
- `practice/search/`: semantic search over cached vectors
- `practice/api/`: FastAPI wrapper
- `practice/analysis/`: offline clustering and corpus inspection
- `practice/build_embedding_cache.py`: precompute and save embeddings
- `practice/main.py`: step 1 runner
- `practice/inspect_embeddings.py`: step 2 embedding inspector

## Run Step 1

```powershell
python -m practice.main
```

## Run Step 2

```powershell
python -m practice.inspect_embeddings
```

## Build Embedding Cache

```powershell
python -m practice.build_embedding_cache
```

## Run Clustering Analysis

```powershell
python -m practice.analysis.clustering
```

## Derive Cluster Labels

```powershell
python -m practice.analysis.cluster_labels
```

## Corpus Term Coverage

```powershell
python -m practice.analysis.corpus_terms
```

## Run API

```powershell
uvicorn practice.api.app:app --reload
```

The API will build the embedding cache automatically on startup if it does not already exist.

## Run With Docker

Build the image:

```powershell
docker build -f Dockerfile.practice -t practice-semantic-search .
```

Run the container:

```powershell
docker run --rm -p 7860:7860 practice-semantic-search
```

Notes:
- The app listens on port `7860` so the same image shape works for Hugging Face Spaces Docker deployments.
- On first startup, the container may need internet access to download the Hugging Face embedding model.
- After the embedding cache is created inside the container, that cache only lives for that container unless you mount a volume.

The clustering script also saves outputs under `data/analysis/<model-name>/`, including:
- `cluster_assignments.csv`
- `cluster_examples.json`
- `cluster_labels.json`
- `corpus_terms.json`
- `outliers.json`
- `similarity_summary.json`
