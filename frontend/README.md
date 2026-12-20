# Cognivex frontend

From the repository root, run these commands in PowerShell.

```powershell
uv sync --all-packages
.\scripts\tasks.ps1 migrate
.\scripts\tasks.ps1 api
```

In another terminal, run `cd frontend`, `npm ci` and `npm run dev`. Open http://localhost:3000/register. The API defaults to http://127.0.0.1:8000. Set `COGNIVEX_API_URL` in frontend/.env.local to change the backend origin. When proxying Next.js, set `COGNIVEX_FRONTEND_ORIGIN` to the exact external origin including scheme and port, without a trailing slash.

## Accounts

- Register with an email address, a password of 12 to 256 characters and a new organization name. The first user is its administrator. Organizations start empty. Each email belongs to one organization. Registration does not verify mailbox ownership.
- Administrators can rename their organization, create email-bound invitations, change roles and suspend or restore members. Share invitation codes privately. They expire after 24 hours, can be used once and are replaced by a new code for the same address in that organization. No email service is configured.
- Existing tenants can bootstrap their first account by calling `POST /v1/auth/invitations` with their existing admin API key and a JSON body containing `email` and `role`. Choose **Join with code** on the registration page.
- Viewers see permitted workspace tasks. Analysts also have reports and the dashboard. Administrators can manage the organization. Start with **Data imports** to load orders.
- The JWT expires after one hour. Sign out revokes the current session. Changes to member access revoke all their sessions. Next.js keeps the JWT in an HttpOnly, SameSite=Strict cookie and forwards it as a bearer token. HTTP is supported on loopback for local development. Use HTTPS in production.
- Configure `COGNIVEX_ENV=prod` and a random `COGNIVEX_SECRET_KEY` of at least 32 characters shared across API workers. Without a configured secret, local JWTs are invalid after API restart. The login and registration limits share a per-email bucket (6/minute, burst 8) and a process-wide bucket (120/minute, burst 30). Existing per-identity limits apply to authenticated requests. Use a shared gateway limiter for multiple workers.
- The API returns 400 for invalid invitations, 401 for invalid credentials or sessions, 403 for unauthorized roles, 404 for unavailable members, 409 for conflicts, 422 for invalid fields and 429 with Retry-After when throttled.

## Reporting

Analysts and admins can open `/overview` and `/monthly-report`. Periods end at the latest month with completed orders. Months without sales inside the recorded range contribute zero, and comparisons require a prior period. Workspace counts cover all time. Currency uses the existing dollar display convention.

Select a month in the overview table to open its daily report. The CSV includes zero-sales days through today, while the on-screen table lists days with sales. Use Print / PDF for a printable copy.

## Verification

Run from the frontend directory with Node 20 or later.

```sh
npm run lint
npm run build
node tests/verify-guidance.mjs
node tests/verify-reports.mjs
node verify-api.mjs
uv run python tests/verify-auth.py
```

The Python test starts real Next.js and FastAPI servers on loopback ports 18305 and 18304 with a temporary SQLite database. It checks registration, login, cookie handling, origin enforcement and logout. The JavaScript verification script runs the built frontend and an isolated mock API on loopback. It checks the request transport for each operation, including file uploads, path and query parameters, typed bodies, audio and streaming. It does not train models or validate production data. Set `TEST_PORT` if port 3299 is occupied.

## Updating the API catalog

From the repository root with Python dependencies installed, run `uv run python frontend/app/generate.py`. This reads FastAPI's OpenAPI schema and role dependencies into `frontend/app/operations.json`. Review the generated differences, update task names and grouping in `frontend/app/catalog.ts`, then repeat verification. Custom payloads such as MCP require explicit handling in the generator and client.

