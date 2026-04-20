#!/usr/bin/env bash
# scripts/smoke_test.sh — End-to-end smoke test for the RL bridge
#
# 1. Starts the arma-rl Docker container in background
# 2. Waits for RL_PORT=<port> on stdout
# 3. Runs bridge/client.py smoke test against it
# 4. Cleans up
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${1:-arma-rl}"
CONTAINER_NAME="arma-rl-smoke-$$"

cleanup() {
    echo "==> Cleaning up container..."
    docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
}
trap cleanup EXIT

echo "==> Starting arma-rl container..."
docker run --rm -d --name "$CONTAINER_NAME" --network=host "$IMAGE" \
    > /dev/null

# Read RL_PORT from container logs (with timeout)
echo "==> Waiting for RL_PORT..."
PORT=""
for i in $(seq 1 60); do
    PORT=$(docker logs "$CONTAINER_NAME" 2>/dev/null | grep -oP 'RL_PORT=\K[0-9]+' || true)
    if [ -n "$PORT" ]; then
        break
    fi
    sleep 0.5
done

if [ -z "$PORT" ]; then
    echo "ERROR: Timed out waiting for RL_PORT"
    docker logs "$CONTAINER_NAME" 2>&1 || true
    exit 1
fi

echo "==> Game listening on port $PORT"
echo "==> Running Python smoke test..."

python3 -m bridge.client --host 127.0.0.1 --port "$PORT" --steps 200

echo "==> Smoke test PASSED!"


