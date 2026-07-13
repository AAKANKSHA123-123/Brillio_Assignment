from __future__ import annotations

from pydantic import BaseModel, Field


class RAGRequest(BaseModel):
    question: str = Field(..., min_length=1)
    use_llm: bool = False
    limit: int = Field(5, ge=1, le=20)


class CitationModel(BaseModel):
    meeting_id: str
    meeting_title: str
    time: float
    speaker: str
    snippet: str
    score: float


class RAGResponseModel(BaseModel):
    question: str
    answer: str
    citations: list[CitationModel]
    retrieval_strategy: str
    latency_ms: float
    model: str
