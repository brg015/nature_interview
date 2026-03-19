from dataclasses import dataclass


@dataclass(slots=True)
class ArxivAbstract:
    id: int
    abstract: str


@dataclass(slots=True)
class SearchResult:
    id: int
    abstract: str
    score: float
