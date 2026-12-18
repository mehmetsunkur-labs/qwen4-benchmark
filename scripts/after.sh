set -e
source env.sh
for x in olong install download; do
 until [ -s "logs/$x.exit" ]; do sleep 5; done
 test "$(cat logs/$x.exit)" = 0
done
until [ "$(curl -fsS http://127.0.0.1:11435/api/ps|python -c "import sys,json;print(len(json.load(sys.stdin)['models']))")" = 0 ]; do sleep 5; done
echo 'repeating 4K baseline with downloads finished and kernels compiled'
PYTHONPATH=scripts python -c "from bench import batch,checks;batch('AA','ollama');checks('AA','ollama')"
curl -fsS http://127.0.0.1:11435/api/generate -d '{"model":"qwen4:latest","keep_alive":0}'
sleep 8
python scripts/matrix.py
