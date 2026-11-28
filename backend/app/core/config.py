from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "InsurAI API"
    environment: str = "development"
    database_url: str = "sqlite:///./insurai.db"
    storage_dir: Path = Path("../storage/uploads")
    max_upload_size: int = 20 * 1024 * 1024
    allowed_origins: str = "http://localhost:5173"
    auth_secret: str = ""
    access_token_expire_minutes: int = 60
    insurance_docs_dir: Path = Path("../data/raw/insurance_documents")
    ocr_model_dir: Path = Path("../storage/ocr_models")
    yolo_model_path: Path | None = None

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("yolo_model_path", mode="before")
    @classmethod
    def empty_model_path_is_unconfigured(cls, value):
        return None if value is None or (isinstance(value, str) and not value.strip()) else value

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]



settings = Settings()
