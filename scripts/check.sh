#!/usr/bin/env bash
# Everything CI runs, locally. Run before every push: ./scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== ruff (lint)";  uvx ruff check .
echo "== mypy (types)"; uv run mypy hermes_lite
echo "== pytest";       uv run pytest -q
echo "All checks passed."
