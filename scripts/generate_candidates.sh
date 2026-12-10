#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python -m jewelry_ai.cli generate --split all --resume "$@"
