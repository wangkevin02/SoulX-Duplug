script_dir=$(dirname "$(realpath "$0")")
root_dir=$(dirname "$(dirname "$script_dir")")
config_py="${root_dir}/dialogue_system/config/get_config.py"

gpu=$(python3 "${config_py}" vad.gpu_id)
host=$(python3 "${config_py}" network.bind_host)
port=$(python3 "${config_py}" vad.port)
echo "Starting VAD server on ${host}:${port}, GPU ${gpu}"

export CUDA_VISIBLE_DEVICES="${gpu}"
cd "$root_dir"
uvicorn server:app \
  --host "${host}" \
  --port "${port}" \
  --workers 1
