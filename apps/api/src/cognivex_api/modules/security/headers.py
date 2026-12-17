"""HTTP security headers. The API serves JSON, so the policy is maximally strict: nothing may
be framed, sniffed, scripted or cached by shared caches."""

from collections.abc import Awaitable, Callable

from fastapi import Request, Response

HEADERS = {
    "X-Content-Type-Options": "nosniff",  # don't let browsers reinterpret JSON as HTML/script
    "X-Frame-Options": "DENY",  # clickjacking
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",  # tenant data must not land in shared caches
    "Cross-Origin-Resource-Policy": "same-origin",
}
DOCS = ("/docs", "/redoc", "/openapi.json")  # Swagger UI needs scripts; keep its own defaults


async def security_headers_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    response = await call_next(request)
    if not request.url.path.startswith(DOCS):
        for k, v in HEADERS.items():
            response.headers.setdefault(k, v)
    return response
