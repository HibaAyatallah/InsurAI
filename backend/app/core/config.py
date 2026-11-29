from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "InsurAI API"
    environment: str = "development"
    database_url: str = "sqlite:///./insurai.db"
    storage_dir: Path = Path("../storage/uploads")
    max_upload_size: int = 20 * 1024 * 1024
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    auth_secret: str = ""
    access_token_expire_minutes: int = 60
    insurance_docs_dir: Path = Path("../data/raw/insurance_documents")
    ocr_model_dir: Path = Path("../storage/ocr_models")
    yolo_model_path: Path | None = Path("../storage/vision_models/yolo11n-seg.pt")
    experimental_damage_model_path: Path | None = Path(
        "../runs/damage_detection/baseline_yolo11n_detection_416_b1_3ep/weights/best.pt"
    )
    rag_index_path: Path = Path("../storage/rag/index.sqlite3")
    rag_upload_dir: Path = Path("../storage/rag_uploads")
    rag_embedding_model: str = "intfloat/multilingual-e5-small"
    rag_chunk_size: int = 900
    rag_chunk_overlap: int = 120
    rag_min_score: float = 0.30
    rag_answer_overlap_threshold: float = 0.80
    rag_llm_provider: str = "ollama"
    rag_llm_base_url: str = "http://localhost:11434"
    rag_llm_model: str = "llama3.2"
    rag_llm_api_key: str = ""
    rag_llm_timeout_seconds: int = 90

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("yolo_model_path", mode="before")
    @classmethod
    def empty_model_path_is_unconfigured(cls, value):
        return None if value is None or (isinstance(value, str) and not value.strip()) else value

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]



settings = Settings()
