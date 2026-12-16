"""Configuration from environment variables (12-factor).

Values come from `COGNIVEX_*` variables or a local `.env` file (git-ignored). Secrets never
have real defaults in code.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COGNIVEX_", env_file=".env", extra="ignore")

    env: str = Field(default="local", description="local | test | prod")
    database_url: str = "sqlite:///./cognivex.db"
    log_level: str = "INFO"
    log_json: bool = True
    model_dir: str = "models"  # git-ignored; trained artefacts per tenant


@lru_cache
def get_settings() -> Settings:
    return Settings()
