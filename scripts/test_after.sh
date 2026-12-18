set -e
source env.sh
until [ -s logs/recheck.exit ]; do sleep 5; done
test "$(cat logs/recheck.exit)" = 0
python scripts/test_launch.py
