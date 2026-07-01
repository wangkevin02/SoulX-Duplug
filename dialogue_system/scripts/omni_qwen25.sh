source ~/.bashrc
script_dir=$(dirname "$(realpath "$0")")
root_dir=$(dirname "$script_dir")
config_py="${root_dir}/config/get_config.py"

conda_env=$(python3 "${config_py}" omni.conda_env)
MODEL=$(python3 "${config_py}" omni.model --resolve-path)
GPU_MEM_UTIL=$(python3 "${config_py}" omni.gpu_memory_utilization)
DTYPE=$(python3 "${config_py}" omni.dtype)
GPU=$(python3 "${config_py}" omni.gpu_id)
PORT=$(python3 "${config_py}" omni.port)
HOST=$(python3 "${config_py}" network.bind_host)

conda activate "${conda_env}"

LOG_DIR="./logs_omni_3b"
mkdir -p "${LOG_DIR}"

echo "Starting model on GPU ${GPU}, port ${PORT}"

CUDA_VISIBLE_DEVICES=${GPU} \
vllm serve "${MODEL}" \
  --host "${HOST}" \
  --compilation_config.cudagraph_mode=PIECEWISE \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --allowed-local-media-path / \
  > "${LOG_DIR}/server_${GPU}.log" 2>&1 &

echo "Server started."
