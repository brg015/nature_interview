from dataclasses import asdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from practice.api.schemas import (
    HealthResponse,
    SearchRequest,
    SearchResultResponse,
    SimilarRequest,
)
from practice.search.service import SearchService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.search_service = SearchService()
    yield


app = FastAPI(
    title="Practice Semantic Search API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    search_service: SearchService = app.state.search_service
    return HealthResponse(
        status="ok",
        model_name=search_service.model_name,
        documents_indexed=len(search_service.metadata),
    )


@app.post("/search", response_model=list[SearchResultResponse])
def search(payload: SearchRequest) -> list[SearchResultResponse]:
    search_service: SearchService = app.state.search_service
    results = search_service.search_by_text(payload.query, top_k=payload.top_k)
    return [SearchResultResponse(**asdict(result)) for result in results]


@app.post("/similar", response_model=list[SearchResultResponse])
def similar(payload: SimilarRequest) -> list[SearchResultResponse]:
    search_service: SearchService = app.state.search_service
    try:
        results = search_service.similar_by_id(payload.paper_id, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return [SearchResultResponse(**asdict(result)) for result in results]
