from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_transcription_model: str = "gpt-transcribe"
    gemini_model: str = "gemini-2.5-flash"
    gemini_fallback_model: str = "gemini-2.5-pro"
    embedding_model: str = "gemini-embedding-2"
    max_upload_mb: int = Field(default=500, ge=1, le=2048)
    job_workers: int = Field(default=2, ge=1, le=8)
    port: int = Field(default=8000, ge=1, le=65535)

    data_dir: Path = Path("./data")
    upload_dir: Path | None = None
    pdf_dir: Path | None = None
    anki_dir: Path | None = None
    db_path: Path | None = None

    @model_validator(mode="after")
    def derive_data_paths(self):
        self.upload_dir = self.upload_dir or self.data_dir / "uploads"
        self.pdf_dir = self.pdf_dir or self.data_dir / "pdfs"
        self.anki_dir = self.anki_dir or self.data_dir / "anki"
        self.db_path = self.db_path or self.data_dir / "studyai.db"
        return self


settings = Settings()
for d in (settings.data_dir, settings.upload_dir, settings.pdf_dir, settings.anki_dir):
    d.mkdir(parents=True, exist_ok=True)
