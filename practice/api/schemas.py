from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="Free-text semantic search query.")
    top_k: int = Field(default=5, ge=1, le=20)


class SimilarRequest(BaseModel):
    paper_id: int
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResultResponse(BaseModel):
    id: int
    abstract: str
    score: float


class HealthResponse(BaseModel):
    status: str
    model_name: str
    documents_indexed: int
