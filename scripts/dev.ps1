<#
.SYNOPSIS
  Developer commands for Bharat Law. Run from the repo root with the venv active.
.EXAMPLE
  .\scripts\dev.ps1 test
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("install", "test", "test-infra", "lint", "typecheck", "up", "down", "api")]
    [string]$Command
)

$ErrorActionPreference = "Stop"
$Compose = "infra/docker-compose.yml"

switch ($Command) {
    "install"    { pip install -e ".[dev]" }
    "test"       { pytest }
    "test-infra" { pytest -m infra }
    "lint"       { ruff check src tests }
    "typecheck"  { mypy }
    "up"         { docker compose -f $Compose up -d }
    "down"       { docker compose -f $Compose down }
    "api"        { uvicorn bharat_law.api.app:app --reload --port 8000 }
}
exit $LASTEXITCODE
