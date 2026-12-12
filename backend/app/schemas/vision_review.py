from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VisionReviewDecision(BaseModel):
    decision: Literal["confirmed", "corrected", "rejected"]
    corrected_category: str | None = Field(default=None, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    observation: str | None = Field(default=None, max_length=4000)
    justification: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def validate_decision_fields(self):
        if self.decision == "corrected":
            if not self.corrected_category or not self.corrected_category.strip():
                raise ValueError("La catégorie corrigée est obligatoire")
            if not self.justification or not self.justification.strip():
                raise ValueError("La justification de la correction est obligatoire")
        if self.decision == "rejected" and (not self.justification or not self.justification.strip()):
            raise ValueError("Le motif du rejet est obligatoire")
        if self.corrected_category is not None:
            self.corrected_category = self.corrected_category.strip()
        return self


class VisionReviewEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    decision: str
    corrected_category: str | None
    description: str | None
    observation: str | None
    justification: str | None
    reviewer_id: int | None
    reviewer_name: str | None
    created_at: datetime


class VisionReviewRead(BaseModel):
    detection_index: int
    decision: str
    corrected_category: str | None
    description: str | None
    observation: str | None
    justification: str | None
    reviewer_id: int | None
    reviewer_name: str | None
    reviewed_at: datetime | None
    history: list[VisionReviewEventRead] = Field(default_factory=list)


class VisionReviewSummary(BaseModel):
    status: str
    total: int
    pending: int
    confirmed: int
    corrected: int
    rejected: int
