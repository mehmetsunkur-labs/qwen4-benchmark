#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source env.sh
exec python scripts/serve.py "$@"
