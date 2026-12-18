set -e
source env.sh
until [ -f logs/base.exit ]; do sleep 5; done
test "$(cat logs/base.exit)" = 0
test "$(ls inputs/long* | wc -l)" = 35
python scripts/ollama_long.py
curl -sf http://127.0.0.1:11435/api/generate -d '{"model":"qwen4:latest","keep_alive":0}'
