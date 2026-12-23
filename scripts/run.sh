#!/usr/bin/env bash
# Run one module from the repository root, for example: bash scripts/run.sh final england
cd "$(dirname "$0")/.." || exit 1
m=$1; shift
PYTHONPATH=src exec python -u -W ignore -m "geoval.$m" "$@"
