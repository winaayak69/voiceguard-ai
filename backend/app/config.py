"""Application configuration loaded from environment variables and defaults."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for VoiceGuard AI."""

    model_config = SettingsConfigDict(
        env_prefix="VG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VoiceGuard AI"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False

    # SQLite WAL Persistence
    database_url: str = "sqlite:///./data/voiceguard.db"
    sqlite_busy_timeout_ms: int = Field(default=30000, ge=1000)
    sqlite_batch_size: int = Field(default=1000, ge=1, le=50000)

    # Storage & Audio Validation
    upload_dir: Path = Path("./data/uploads")
    policies_dir: Path = Path("./policies")
    max_audio_size_mb: float = Field(default=25.0, gt=0)
    max_audio_duration_sec: float = Field(default=1800.0, gt=0)
    allowed_audio_extensions: str = "wav,mp3,m4a,ogg,flac"

    # Untrusted Transcript Input Bounds
    max_transcript_chars: int = Field(default=200_000, ge=100)

    # Faster-Whisper STT
    whisper_model_size: str = Field(
        default="base",
        validation_alias=AliasChoices("WHISPER_MODEL_SIZE", "VG_WHISPER_MODEL_SIZE"),
    )
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    stt_timeout_sec: float = Field(default=120.0, gt=0)

    # LLM Contextual Detector (optional; deterministic rules run independently)
    llm_mode: Literal["disabled", "live"] = Field(
        default="disabled",
        validation_alias=AliasChoices("LLM_MODE", "VG_LLM_MODE"),
    )
    llm_provider: Literal["openai_compatible", "ollama"] = Field(
        default="openai_compatible",
        validation_alias=AliasChoices("LLM_PROVIDER", "VG_LLM_PROVIDER"),
    )
    llm_required: bool = Field(
        default=False,
        validation_alias=AliasChoices("LLM_REQUIRED", "VG_LLM_REQUIRED"),
    )
    llm_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("LLM_BASE_URL", "VG_LLM_BASE_URL"),
    )
    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_KEY", "VG_LLM_API_KEY"),
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("LLM_MODEL", "VG_LLM_MODEL"),
    )
    llm_timeout_sec: float = Field(
        default=20.0,
        gt=0,
        validation_alias=AliasChoices("LLM_TIMEOUT_SEC", "VG_LLM_TIMEOUT_SEC"),
    )

    # API / UI
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"

    @field_validator("allowed_audio_extensions")
    @classmethod
    def _normalize_extensions(cls, value: str) -> str:
        parts = [ext.strip().lower().lstrip(".") for ext in value.split(",") if ext.strip()]
        if not parts:
            raise ValueError("At least one allowed audio extension must be configured")
        return ",".join(parts)

    @property
    def max_audio_size_bytes(self) -> int:
        return int(self.max_audio_size_mb * 1024 * 1024)

    @property
    def allowed_audio_extensions_set(self) -> frozenset[str]:
        return frozenset(ext for ext in self.allowed_audio_extensions.split(",") if ext)

    def ensure_directories(self) -> None:
        """Create required local runtime directories if they do not exist."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.policies_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///") and ":memory:" not in self.database_url:
            db_path = Path(self.database_url.removeprefix("sqlite:///"))
            if db_path.parent:
                db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
