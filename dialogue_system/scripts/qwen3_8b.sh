source ~/.bashrc
script_dir=$(dirname "$(realpath "$0")")
root_dir=$(dirname "$script_dir")
config_py="${root_dir}/config/get_config.py"

conda_env=$(python3 "${config_py}" vllm.conda_env)
MODEL=$(python3 "${config_py}" vllm.model --resolve-path)
GPU_MEM_UTIL=$(python3 "${config_py}" vllm.gpu_memory_utilization)
DTYPE=$(python3 "${config_py}" vllm.dtype)
GPU=$(python3 "${config_py}" vllm.gpu_id)
PORT=$(python3 "${config_py}" vllm.port)
HOST=$(python3 "${config_py}" network.bind_host)

conda activate "${conda_env}"

LOG_DIR="./logs_qwen3_8b_single"
mkdir -p "${LOG_DIR}"
export VLLM_DISABLE_COMPILE_CACHE=1

echo "Starting vLLM on GPU ${GPU}, port ${PORT}"

CUDA_VISIBLE_DEVICES=${GPU} \
vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --max-model-len 32768 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --allowed-local-media-path / \
  > "${LOG_DIR}/server_gpu${GPU}.log" 2>&1 &

echo "All servers started."
echo "Ports: GPU ${GPU} -> Port ${PORT}"
echo "Logs: ${LOG_DIR}"
