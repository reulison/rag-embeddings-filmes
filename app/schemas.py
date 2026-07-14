from __future__ import annotations

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)


class RecommendationItem(BaseModel):
    title: str
    content_type: str
    release_year: int
    genres: list[str]
    thumbnail_url: str | None = None
    similarity_score: float
    rerank_score: float
    reason: str


class RecommendationResponse(BaseModel):
    query: str
    generated_answer: str
    recommendations: list[RecommendationItem]
    cached: bool
