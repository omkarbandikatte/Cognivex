"""Configuration from environment variables (12-factor).

Values come from `COGNIVEX_*` variables or a local `.env` file (git-ignored). Secrets never
have real defaults in code.
"""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COGNIVEX_", env_file=".env", extra="ignore")

    env: str = Field(default="local", description="local | test | prod")
    database_url: str = "sqlite:///./cognivex.db"
    log_level: str = "INFO"
    log_json: bool = True
    model_dir: str = "models"  # git-ignored; trained artefacts per tenant
    ollama_url: str | None = None  # e.g. http://localhost:11434 (free local models); off by default
    ollama_model: str = "llama3.2:1b"
    llm_daily_token_budget: int = 200_000  # per tenant, rolling 24h
    # HMAC key for audit-log chaining and model-artefact signing. Required when env=prod;
    # local/test fall back to a fixed, publicly known development key (with a warning).
    secret_key: SecretStr | None = None
    rate_limit_per_minute: int = 600  # per API key; 0 disables (tests, load tests)
    rate_limit_burst: int = 120
    # Azure: authenticate to PostgreSQL with the managed identity's Entra ID token (no password)
    db_entra_auth: bool = False

    def signing_key(self) -> bytes:
        if self.secret_key is not None and len(self.secret_key.get_secret_value()) >= 32:
            return self.secret_key.get_secret_value().encode()
        if self.env == "prod":
            raise RuntimeError("COGNIVEX_SECRET_KEY (>= 32 chars) is required in production")
        return DEV_SIGNING_KEY


DEV_SIGNING_KEY = b"cognivex-development-key-not-secret-do-not-use-in-prod"


@lru_cache
def get_settings() -> Settings:
    return Settings()
