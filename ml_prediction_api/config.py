"""Configuration settings for the ML Prediction API."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True

    # Model settings
    model_path: Path = Path("models/model.joblib")
    model_version: str = "1.0.0"

    # Logging
    log_level: str = "INFO"

    # CORS
    cors_origins: list[str] = ["*"]


settings = Settings()
