param(
  [switch]$Tunnel,
  [switch]$Cpu,
  [switch]$Build,
  [string]$Token = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $RepoRoot

try {
  if ($Token) {
    $env:OMR_SHARED_TOKEN = $Token
  }

  $composeArgs = @("compose", "-f", "docker-compose.yml")
  if ($Cpu) {
    $composeArgs += @("-f", "docker-compose.cpu.yml")
  }
  if ($Tunnel) {
    $composeArgs += @("--profile", "tunnel")
  }

  $upArgs = @("up", "-d")
  if ($Build) {
    $upArgs += "--build"
  }

  Write-Host "Starting HOMR Studio..." -ForegroundColor Cyan
  & docker @composeArgs @upArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Docker compose failed (exit $LASTEXITCODE)."
  }

  Write-Host "Waiting for health check on http://localhost:8100/health ..." -ForegroundColor Gray
  $healthy = $false
  for ($i = 0; $i -lt 25; $i++) {
    try {
      $resp = Invoke-RestMethod -Uri "http://localhost:8100/health" -TimeoutSec 2
      if ($resp.status -eq "ok") {
        $healthy = $true
        $accel = if ($resp.cuda_available) { "NVIDIA CUDA GPU" } else { "CPU" }
        Write-Host "HOMR Studio Ready! Mode: $accel" -ForegroundColor Green
        Write-Host "  Web UI & API : http://localhost:8100" -ForegroundColor White
        Write-Host "  OpenAPI Docs : http://localhost:8100/docs" -ForegroundColor Gray
        break
      }
    } catch {
      Start-Sleep -Seconds 1
    }
  }

  if (-not $healthy) {
    Write-Host "Still starting. Check logs with: docker logs -f homr-studio" -ForegroundColor Yellow
  }

  if ($Tunnel) {
    Write-Host ""
    Write-Host "Waiting for Cloudflare HTTPS Quick Tunnel URL (for phone/mobile access)..." -ForegroundColor Gray
    $tunnelUrl = $null
    for ($i = 0; $i -lt 25; $i++) {
      $logs = & docker logs homr-studio-tunnel 2>&1 | Out-String
      if ($logs -match "https://[a-z0-9-]+\.trycloudflare\.com") {
        $tunnelUrl = $Matches[0]
        break
      }
      Start-Sleep -Seconds 1
    }
    if ($tunnelUrl) {
      Write-Host "Mobile HTTPS URL: $tunnelUrl" -ForegroundColor Green
      if ($Token) {
        Write-Host "  X-OMR-Token   : $Token" -ForegroundColor Yellow
      }
    } else {
      Write-Host "Tunnel URL not ready yet. Run: docker logs homr-studio-tunnel" -ForegroundColor Yellow
    }
  }
} finally {
  Pop-Location
}
