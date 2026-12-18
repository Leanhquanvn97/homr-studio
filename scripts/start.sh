#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

USE_CPU=false
USE_TUNNEL=false
DO_BUILD=false

for arg in "$@"; do
  case "$arg" in
    --cpu) USE_CPU=true ;;
    --tunnel) USE_TUNNEL=true ;;
    --build) DO_BUILD=true ;;
    *) echo "Unknown option: $arg (supported: --cpu, --tunnel, --build)"; exit 1 ;;
  esac
done

COMPOSE_ARGS=(-f docker-compose.yml)
if [[ "$USE_CPU" == "true" ]]; then
  COMPOSE_ARGS+=(-f docker-compose.cpu.yml)
fi
if [[ "$USE_TUNNEL" == "true" ]]; then
  COMPOSE_ARGS+=(--profile tunnel)
fi

UP_ARGS=(up -d)
if [[ "$DO_BUILD" == "true" ]]; then
  UP_ARGS+=(--build)
fi

echo "Starting HOMR Studio..."
docker compose "${COMPOSE_ARGS[@]}" "${UP_ARGS[@]}"

echo "Waiting for http://localhost:${HOMR_PORT:-8100}/health ..."
for _ in $(seq 1 25); do
  if curl -fsS "http://localhost:${HOMR_PORT:-8100}/health" >/dev/null 2>&1; then
    echo "HOMR Studio Ready at http://localhost:${HOMR_PORT:-8100}"
    break
  fi
  sleep 1
done

if [[ "$USE_TUNNEL" == "true" ]]; then
  echo "Waiting for Cloudflare HTTPS Quick Tunnel URL..."
  for _ in $(seq 1 25); do
    URL="$(docker logs homr-studio-tunnel 2>&1 | grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' | head -n 1 || true)"
    if [[ -n "$URL" ]]; then
      echo "Mobile HTTPS URL: $URL"
      exit 0
    fi
    sleep 1
  done
  echo "Check tunnel logs: docker logs homr-studio-tunnel"
fi
