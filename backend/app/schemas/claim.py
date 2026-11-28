from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.entities import ClaimStatus


class VehicleCreate(BaseModel):
    make: str | None = Field(default=None, max_length=80)
    model: str | None = Field(default=None, max_length=80)
    year: int | None = Field(default=None, ge=1886, le=2100)
    registration: str | None = Field(default=None, max_length=40)
    vin: str | None = Field(default=None, max_length=40)


class ClaimCreate(BaseModel):
    title: str = Field(min_length=3, max_length=180)
    insured_name: str = Field(min_length=2, max_length=160)
    description: str = Field(min_length=5, max_length=10000)
    accident_date: datetime | None = None
    location: str | None = Field(default=None, max_length=255)
    estimated_amount: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vehicle: VehicleCreate | None = None

    @field_validator("title", "insured_name", "description")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Ce champ ne peut pas être vide")
        return value


class ClaimUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=3, max_length=180)
    insured_name: str | None = Field(default=None, min_length=2, max_length=160)
    description: str | None = Field(default=None, min_length=5, max_length=10000)
    accident_date: datetime | None = None
    location: str | None = Field(default=None, max_length=255)
    estimated_amount: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    status: ClaimStatus | None = None

    @field_validator("title", "insured_name", "description", "status")
    @classmethod
    def required_update_fields_cannot_be_null(cls, value):
        if value is None:
            raise ValueError("Ce champ ne peut pas être nul")
        return value

    @field_validator("title", "insured_name", "description", "location")
    @classmethod
    def update_text_must_not_be_blank(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Ce champ ne peut pas être vide")
        return value


class VehicleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    make: str | None
    model: str | None
    year: int | None
    registration: str | None
    vin: str | None


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    filename: str
    content_type: str
    file_size: int
    document_type: str
    extraction_status: str
    uploaded_at: datetime


class ClaimRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    reference: str
    title: str
    insured_name: str | None
    description: str
    accident_date: datetime | None
    location: str | None
    status: ClaimStatus
    estimated_amount: float | None
    created_at: datetime
    vehicles: list[VehicleRead] = Field(default_factory=list)
    documents: list[DocumentRead] = Field(default_factory=list)
