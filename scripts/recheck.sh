set -e
source env.sh
until [ -s logs/matrix.exit ];do sleep 5;done
test "$(cat logs/matrix.exit)" = 0
if [ ! -f results/G2-4096-check-9.json ]; then
 cp logs/split-server.log logs/initial-cpu-detection.log
 python scripts/split.py
fi
