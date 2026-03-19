# AI Engineering Manager Interview
You are invited to a live coding session with the AI Tech Lead, as well as with a Machine Learning Operations engineer.

This repository contains the environment required for the AI Engineering Manager interview at Springer Nature.

Please prepare your environment by setting up your editor.
Optional preparation:
AI assistant
Docker
Python environment

## Quick Start (Windows)

### 1. Install prerequisites
- Python 3.12+
- Docker Desktop (optional, for container flow)

### 2. Create and use a virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the FastAPI app locally
```powershell
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 4. Build and run with Docker
```powershell
docker build -t nature-interview .
docker run --rm -p 7860:7860 nature-interview
```

## Hugging Face Spaces (Docker) Notes
- This repo includes a Dockerfile that serves FastAPI on port `7860`, which aligns with Hugging Face Spaces Docker apps.
- If you push this repo to a Space with Docker runtime, the container should start using:
  - `uvicorn app:app --host 0.0.0.0 --port 7860`

### Health checks
- `GET /health` returns a status payload.
- `GET /` returns a simple API description.
