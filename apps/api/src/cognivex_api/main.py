"""Application factory.

`create_app(settings)` builds a fresh app with its own engine, which is what tests use to get an
isolated in-memory database. `app` is the default instance for `uvicorn cognivex_api.main:app`.
"""

import hmac
import logging
import secrets

from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text

from cognivex_api import models  # noqa: F401  (registers tables)
from cognivex_api.core.config import DEV_SIGNING_KEY, Settings, get_settings
from cognivex_api.core.db import entra_token_provider, make_engine, make_session_factory
from cognivex_api.core.logging import configure_logging, request_context_middleware
from cognivex_api.core.model_store import ModelStore
from cognivex_api.core.observability import Metrics
from cognivex_api.core.torch_runtime import configure_torch
from cognivex_api.modules.agents.api import router as agents_router
from cognivex_api.modules.audio.api import router as audio_router
from cognivex_api.modules.audit import service as audit_service
from cognivex_api.modules.features.api import router as features_router
from cognivex_api.modules.genai.api import router as genai_router
from cognivex_api.modules.genai.service import build_gateway
from cognivex_api.modules.genai.tokens import ContextOverflowError
from cognivex_api.modules.identity.api import router as identity_router
from cognivex_api.modules.ingestion.api import router as ingestion_router
from cognivex_api.modules.insights.api import router as insights_router
from cognivex_api.modules.insights.reporting import router as reporting_router
from cognivex_api.modules.llm.api import router as llm_router
from cognivex_api.modules.mlops.api import router as mlops_router
from cognivex_api.modules.neural.api import router as neural_router
from cognivex_api.modules.rag.api import router as rag_router
from cognivex_api.modules.rag.service import IndexCache
from cognivex_api.modules.rl.api import router as rl_router
from cognivex_api.modules.security.api import router as security_router
from cognivex_api.modules.security.headers import security_headers_middleware
from cognivex_api.modules.security.output_guard import new_canary
from cognivex_api.modules.security.ratelimit import TokenBucketLimiter
from cognivex_api.modules.text.api import router as text_router
from cognivex_api.modules.vision.api import router as vision_router

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    configure_torch()
    engine = make_engine(
        settings.database_url, entra_token_provider() if settings.db_entra_auth else None
    )

    app = FastAPI(title="Cognivex API", version="0.1.0")
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)
    key = settings.signing_key()  # raises in prod without a real secret: fail closed at startup
    if key == DEV_SIGNING_KEY:
        logging.getLogger("cognivex").warning("using the public development signing key")
    app.state.jwt_key = (
        secrets.token_bytes(32)
        if key == DEV_SIGNING_KEY
        else hmac.digest(key, b"cognivex.jwt.v1", "sha256")
    )
    app.state.auth_limit = TokenBucketLimiter(per_minute=6, burst=8)
    app.state.auth_global = TokenBucketLimiter(per_minute=120, burst=30)
    audit_service.configure(key)
    app.state.model_store = ModelStore(settings.model_dir, signing_key=key)
    app.state.rate_limiter = (
        TokenBucketLimiter(settings.rate_limit_per_minute, settings.rate_limit_burst)
        if settings.rate_limit_per_minute > 0
        else None
    )
    app.state.gateway = build_gateway(settings)
    app.state.rag_indexes = IndexCache()
    app.state.metrics = Metrics()
    app.state.canary = new_canary()
    app.middleware("http")(security_headers_middleware)
    app.middleware("http")(request_context_middleware)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        """Liveness: the process is up. Doesn't touch dependencies."""
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready(response: Response) -> dict[str, str]:
        """Readiness: can we serve traffic? Checks the database."""
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception:
            log.exception("readiness check failed")
            response.status_code = 503
            return {"status": "unavailable"}
        return {"status": "ready"}

    for router in (
        identity_router,
        insights_router,
        reporting_router,
        ingestion_router,
        features_router,
        neural_router,
        text_router,
        llm_router,
        genai_router,
        rag_router,
        vision_router,
        audio_router,
        agents_router,
        rl_router,
        mlops_router,
        security_router,
    ):
        app.include_router(router)

    @app.exception_handler(ContextOverflowError)
    def _too_large(request: Request, exc: ContextOverflowError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=413)

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError) -> Response:
        if request.url.path.startswith("/v1/auth/"):
            return JSONResponse(
                status_code=422,
                content={"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]},
            )
        return await request_validation_exception_handler(request, exc)

    return app


app = create_app()
