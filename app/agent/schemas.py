from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    intent: Literal["kb_question", "complex_question", "note_save", "note_search", "memory", "chitchat"]
    sub_queries: list[str] = Field(default_factory=list)
    needs_kb: bool = False


class MemoryFact(BaseModel):
    content: str
    category: Literal["preference", "interest", "goal", "fact"]
    importance: int = Field(default=3, ge=1, le=5)


class MemoryExtraction(BaseModel):
    facts: list[MemoryFact] = Field(default_factory=list)


class SessionSummary(BaseModel):
    summary: str
    open_topics: list[str] = Field(default_factory=list)


class GroundingResult(BaseModel):
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    cited_sources: list[str] = Field(default_factory=list)


class JudgeResult(BaseModel):
    score: float = Field(ge=0, le=1)
    covered_points: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    reason: str = ""
