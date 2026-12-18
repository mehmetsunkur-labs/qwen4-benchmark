export ROOT="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
cd "$ROOT"
export HOME="$ROOT/home" UV_CACHE_DIR="$ROOT/home/uv" UNSLOTH_HOME="$ROOT/home/.unsloth" UNSLOTH_NO_TORCH=1 UNSLOTH_SKIP_AUTOSTART=1 XDG_CONFIG_HOME="$HOME/.config"
export XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share" XDG_CACHE_HOME="$HOME/.cache" HF_HOME="$HOME/huggingface" PATH="$ROOT/venv/bin:$PATH" PYTHONUNBUFFERED=1
# GPU UUIDs for the main (RTX 3090) and secondary (RTX 3060) cards. Set them in env.local.sh,
# or let them be detected by name from nvidia-smi.
[ -f "$ROOT/env.local.sh" ] && source "$ROOT/env.local.sh"
_gpu() { nvidia-smi --query-gpu=name,uuid --format=csv,noheader 2>/dev/null | awk -F', ' -v n="$1" 'index($1,n){print $2;exit}'; }
export G3090="${G3090:-$(_gpu 3090)}" G3060="${G3060:-$(_gpu 3060)}"
unset -f _gpu
