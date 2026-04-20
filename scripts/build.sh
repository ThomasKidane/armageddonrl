#!/usr/bin/env bash
# scripts/build.sh — Build the RL_MODE Docker image
#
# Usage:
#   ./scripts/build.sh          # build image tagged 'arma-rl'
#   ./scripts/build.sh --no-cache  # rebuild from scratch
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> Building arma-rl Docker image..."
docker build -f Dockerfile.rl -t arma-rl "$@" .
echo "==> Done. Run with:  docker run --rm --network=host arma-rl"


