<#
.SYNOPSIS
    Windows equivalent of the Makefile. Run from the repository root:

        .\scripts\tasks.ps1 install
        .\scripts\tasks.ps1 check
        .\scripts\tasks.ps1 api

    If PowerShell blocks the script ("running scripts is disabled"), allow local scripts for
    your user once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("help", "install", "lint", "format", "typecheck", "test", "check",
                 "docs", "docs-serve", "migrate", "seed", "api", "stream-demo", "demo",
                 "db-up", "db-down", "image", "bicep")]
    [string]$Task = "help"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)   # repository root

function Invoke-Step([string]$Exe, [string[]]$Arguments) {
    Write-Host "> $Exe $($Arguments -join ' ')" -ForegroundColor Cyan
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "'$Exe $($Arguments -join ' ')' failed (exit $LASTEXITCODE)" }
}

switch ($Task) {
    "help" {
        Get-Help $PSCommandPath -Detailed | Out-Host
        Write-Host "Tasks: install lint format typecheck test check docs docs-serve migrate seed api stream-demo demo db-up db-down image bicep"
    }
    "install"    { Invoke-Step uv @("sync", "--all-groups") }
    "lint"       { Invoke-Step uv @("run", "ruff", "check", "."); Invoke-Step uv @("run", "ruff", "format", "--check", ".") }
    "format"     { Invoke-Step uv @("run", "ruff", "check", "--fix", "."); Invoke-Step uv @("run", "ruff", "format", ".") }
    "typecheck"  { Invoke-Step uv @("run", "mypy", "packages", "apps") }
    "test"       { Invoke-Step uv @("run", "pytest") }
    "check" {
        & $PSCommandPath lint
        & $PSCommandPath typecheck
        & $PSCommandPath test
    }
    "docs"       { Invoke-Step uv @("run", "--group", "docs", "mkdocs", "build") }
    "docs-serve" { Invoke-Step uv @("run", "--group", "docs", "mkdocs", "serve", "-a", "127.0.0.1:8001") }
    "migrate" {
        Push-Location apps/api
        try { Invoke-Step uv @("run", "alembic", "upgrade", "head") } finally { Pop-Location }
    }
    "seed"        { Invoke-Step uv @("run", "cognivex", "seed") }
    "stream-demo" { Invoke-Step uv @("run", "cognivex", "stream-demo") }
    "demo"        { Invoke-Step uv @("run", "cognivex", "demo") }
    "api"         { Invoke-Step uv @("run", "uvicorn", "cognivex_api.main:app", "--reload") }
    "db-up"       { Invoke-Step docker @("compose", "up", "-d", "db") }
    "db-down"     { Invoke-Step docker @("compose", "down") }
    "image"       { Invoke-Step docker @("build", "-f", "infra/docker/api.Dockerfile", "-t", "cognivex-api:dev", ".") }
    "bicep"       { Invoke-Step az @("bicep", "build", "--file", "infra/azure/main.bicep", "--stdout") | Out-Null; Write-Host "Bicep templates compile." }
}
