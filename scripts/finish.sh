set -e
source env.sh
until [ -s logs/matrix.exit ]; do sleep 3; done
if [ "$(cat logs/matrix.exit)" != 0 ];then
 echo "Resuming after streaming protocol fix"
 CUDA_VISIBLE_DEVICES="$G3090" Q4_KV=q4_0 Q4_QUANT=UD-IQ4_XS HF_HUB_OFFLINE=1 UNSLOTH_LLAMA_CPP_PATH="$UNSLOTH_HOME/llama.cpp" python scripts/run_unsloth.py FL 262144 4 >logs/run-FL-2.log 2>&1
fi
if ! [ -f results/G2-4096-check-9.json ]; then python scripts/split.py >logs/recheck 2>&1;fi
python scripts/test_launch.py
