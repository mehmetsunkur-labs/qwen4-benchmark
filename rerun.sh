#!/usr/bin/env bash
# Repeat this suite on the current machine without overwriting the original results.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source env.sh
suite="$ROOT/repeats/$(date +%Y%m%d-%H%M%S)"
if [ "${1:-}" = "--check" ]; then
 python -m py_compile scripts/*.py
 test -x "$UNSLOTH_HOME/llama.cpp/llama-server"
 test -r models/qwen4-35b-a3b-q4_K_M.gguf
 test "$(find models/UD-* -type f -name '*.gguf' | wc -l)" -eq 6
 test "$(ls inputs/long-* | wc -l)" -eq 35
 echo "Local files and Python syntax OK."
 exit 0
fi
if [ "$#" -ne 0 ]; then echo 'Usage: ./rerun.sh [--check]' >&2; exit 2; fi
mkdir -p "$suite"/{logs,results,report}
for item in inputs models scripts venv;do ln -s "$ROOT/$item" "$suite/$item";done
echo "Writing to $suite"
cd "$suite"
python - <<'PY'
import socket
for port in (11435,18081):
 with socket.socket() as s:
  s.bind(('127.0.0.1',port))
PY
bash scripts/ollama.sh >logs/oa-smoke 2>&1 &
oa=$!
trap 'kill "$oa" 2>/dev/null || true;wait "$oa" 2>/dev/null || true' EXIT
for i in $(seq 1 60);do
 if curl -fsS --max-time 2 http://127.0.0.1:11435/api/version >/dev/null 2>&1; then break; fi
 sleep 1
done
kill -0 "$oa"
export PYTHONPATH="$suite/scripts"
python -c "from bench import batch;batch('A','ollama')" | tee logs/base
python scripts/ollama_long.py | tee logs/olong
python -c "from bench import batch,checks;batch('AA','ollama');checks('AA','ollama')" | tee logs/aa
curl -fsS http://127.0.0.1:11435/api/generate -d '{"model":"qwen4:latest","keep_alive":0}' >/dev/null
kill "$oa";wait "$oa" || true
trap - EXIT
sleep 5
python scripts/matrix.py |tee logs/matrix
python scripts/summarize.py --validate
if grep -q '"winner": "F"' results/selection.txt;then python scripts/charts.py;fi
echo "$suite/report"
