#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs/runs
echo "Starting live TensorBoard dashboard at http://127.0.0.1:6006 ..."
exec .venv/bin/tensorboard --logdir outputs/runs --host 127.0.0.1 --port 6006
