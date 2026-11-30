from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return value.strip()


class AnalysisReportRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    claim_id: int
    summary: str
    recommendations: str | None
    confidence: float | None
    evidence: list[dict[str, Any]] | None
    analysis: dict[str, Any] | None
    created_at: datetime


class DocumentListRead(BaseModel):
    id: int
    claim_id: int
    claim_reference: str
    claim_title: str
    filename: str
    content_type: str
    file_size: int
    document_type: str
    extraction_status: str
    uploaded_at: datetime
