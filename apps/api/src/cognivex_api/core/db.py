"""SQLAlchemy 2.0 setup.

One `Engine` per process holds the connection pool. Each request gets its own `Session`
(a unit of work) through the `get_session` dependency, and it's always closed afterwards.
"""

from collections.abc import Callable, Iterator
from typing import Annotated, Any

from fastapi import Depends, Path, Request
from pydantic import Field
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    """Base class for all ORM models; `Base.metadata` is what Alembic migrates."""


TokenProvider = Callable[[], str]
ENTRA_POSTGRES_SCOPE = "https://ossrdbms-aad.database.windows.net/.default"


def entra_token_provider() -> TokenProvider:
    """Passwordless PostgreSQL on Azure: the app's managed identity gets a short-lived Entra ID
    access token and presents it as the password. No database password exists anywhere.
    Imported lazily: `azure-identity` is only installed with the `azure` extra."""
    from azure.identity import DefaultAzureCredential

    credential = DefaultAzureCredential()
    return lambda: str(credential.get_token(ENTRA_POSTGRES_SCOPE).token)


def inject_token(cparams: dict[str, Any], provider: TokenProvider) -> None:
    cparams["password"] = provider()  # fetched per NEW connection; the SDK caches until expiry


def make_engine(url: str, token_provider: TokenProvider | None = None) -> Engine:
    if url.startswith("sqlite"):
        kwargs: dict[str, object] = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool  # one shared in-memory DB for tests
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _record):  # type: ignore[no-untyped-def]
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        return engine
    if token_provider is None:
        return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10)
    # Tokens live ~60-90 min. Recycling pooled connections every 30 min means no connection
    # outlives the token it authenticated with.
    engine = create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10, pool_recycle=1800)

    @event.listens_for(engine, "do_connect")
    def _token(dialect, conn_rec, cargs, cparams):  # type: ignore[no-untyped-def]
        inject_token(cparams, token_provider)

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def get_session(request: Request) -> Iterator[Session]:
    factory: sessionmaker[Session] = request.app.state.session_factory
    with factory() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


# Primary keys are 32-bit INTEGER on PostgreSQL. Bounding path ids here turns an out-of-range id
# into a 422 instead of a driver overflow (500). Found by API fuzzing with id 2**63.
DbId = Annotated[int, Path(ge=1, le=2_147_483_647)]
# numpy and torch seeds must fit in 32 bits.
Seed = Annotated[int, Field(ge=0, le=2**32 - 1)]
