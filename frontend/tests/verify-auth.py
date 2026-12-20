"""Run after npm run build with the project Python environment."""

import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
API = "http://127.0.0.1:18304"
UI = "http://127.0.0.1:18305"


def wait_for(process: subprocess.Popen[bytes], url: str) -> None:
    for _ in range(180):
        if process.poll() is not None:
            raise RuntimeError(f"Server failed to start on {url}")
        try:
            if httpx.get(url, timeout=3).is_success:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise TimeoutError(url)


def check() -> None:
    with httpx.Client(base_url=UI, headers={"Origin": UI, "X-Cognivex": "1"}) as browser:
        login = "/account?action=login"
        me = "/account?action=me"
        creds = {"email": "owner@example.com", "password": secrets.token_urlsafe(24)}
        assert browser.post(me).status_code == 401
        register = browser.post("/account?action=register", json={**creds, "organization": "Demo"})
        assert register.status_code == 201, register.status_code
        assert register.json()["role"] == "admin" and "access_token" not in register.json()
        cookie = register.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie
        old = browser.cookies["cvx_session"]
        assert browser.post(me).json()["email"] == creds["email"]
        created = browser.post(
            "/execute?task=/v1/rag/documents",
            json={"title": "Handbook", "markdown": "# Welcome", "min_role": "analyst"},
        )
        assert created.status_code == 201
        library = "/execute?task=/v1/rag/library"
        entry = browser.post(library).json()["documents"][0]
        assert entry["title"] == "Handbook"
        assert (
            browser.post(library + "&document_id=" + str(entry["id"])).json()["content"]
            == "# Welcome"
        )
        dashboard = browser.post("/dashboard").json()
        assert dashboard["months"] == []
        assert dashboard["counts"]["documents"] == 1
        assert browser.post("/dashboard?month=2025-02").json()["days"] == []
        for path in ("/overview", "/monthly-report"):
            assert browser.get(path).status_code == 200
        assert browser.post("/execute?task=/v1/insights/revenue-trend").status_code == 200
        assert (
            browser.post(
                "/account?action=logout", headers={"Origin": "https://example.com"}
            ).status_code
            == 403
        )
        assert browser.post("/account?action=logout").status_code == 204
        assert not browser.cookies
        assert browser.post(me, headers={"Cookie": "cvx_session=" + old}).status_code == 401
        assert browser.post(login, json=creds).status_code == 200
        assert browser.cookies["cvx_session"] != old
        print("Verified end-to-end account and workspace flow.")


def main() -> None:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node is required")
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "COGNIVEX_DATABASE_URL": "sqlite:///" + Path(tmp, "auth.db").as_posix(),
            "COGNIVEX_MODEL_DIR": tmp,
            "COGNIVEX_ENV": "test",
            "COGNIVEX_API_URL": API,
            "COGNIVEX_FRONTEND_ORIGIN": UI,
        }
        subprocess.run(
            [sys.executable, "-m", "alembic", "-c", "apps/api/alembic.ini", "upgrade", "head"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        children = []
        try:
            children.append(
                subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "cognivex_api.main:app", "--port", "18304"],
                    cwd=ROOT,
                    env=env,
                )
            )
            children.append(
                subprocess.Popen(  # noqa: S603 - fixed Next.js arguments
                    [
                        node,
                        "node_modules/next/dist/bin/next",
                        "start",
                        "-H",
                        "127.0.0.1",
                        "-p",
                        "18305",
                    ],
                    cwd=ROOT / "frontend",
                    env=env,
                )
            )
            wait_for(children[0], API + "/health")
            wait_for(children[1], UI + "/login")
            check()
        finally:
            for child in children:
                child.terminate()
                child.wait(timeout=10)


if __name__ == "__main__":
    main()
