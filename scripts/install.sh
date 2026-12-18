set -e
source env.sh
uv venv --python /usr/bin/python3 venv
uv pip install --no-deps --python venv/bin/python unsloth==2026.12.11 unsloth-zoo==2026.12.9
S="$ROOT/venv/lib/python3.12/site-packages/studio"
python "$S/install_llama_prebuilt.py" --install-dir "$UNSLOTH_HOME/llama.cpp" --llama-backend cuda --published-release-tag b13171-mix-8dc11a8 > logs/backend 2>&1 &
backend=$!
uv pip install --python venv/bin/python pydantic psutil nvidia-ml-py
uv pip install --python venv/bin/python --no-deps -r "$S/backend/requirements/no-torch-runtime.txt"
uv pip install --python venv/bin/python -r "$S/backend/requirements/studio.txt"
unsloth run --help > logs/help
wait $backend
