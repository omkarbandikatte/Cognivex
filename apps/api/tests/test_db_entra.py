"""Passwordless PostgreSQL: the engine asks the token provider for a fresh token on every
new connection and never stores a password in the URL."""

import pytest
from sqlalchemy.exc import OperationalError

from cognivex_api.core.db import inject_token, make_engine


def test_inject_token_sets_password() -> None:
    params: dict[str, object] = {"user": "cvxdev-api-id"}
    inject_token(params, lambda: "tok-123")
    assert params == {"user": "cvxdev-api-id", "password": "tok-123"}


def test_each_new_connection_fetches_a_token() -> None:
    calls: list[int] = []

    def provider() -> str:
        calls.append(1)
        return "short-lived-token"

    # Port 1 on localhost: nothing listens, so the connection fails AFTER the token hook ran.
    engine = make_engine(
        "postgresql+psycopg://cvx@127.0.0.1:1/cognivex?connect_timeout=1", provider
    )
    assert engine.pool._recycle == 1800  # no pooled connection outlives its token
    for _ in range(2):
        with pytest.raises(OperationalError):
            engine.connect()
    assert len(calls) == 2
    assert "short-lived-token" not in str(engine.url)  # the secret is never part of the URL
