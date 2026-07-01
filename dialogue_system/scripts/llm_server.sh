source ~/.bashrc

script_dir=$(dirname "$(realpath "$0")")
root_dir=$(dirname "$script_dir")
config_py="${root_dir}/config/get_config.py"

conda_env=$(python3 "${config_py}" llm.conda_env)
gpu=$(python3 "${config_py}" llm.gpu_id)
host=$(python3 "${config_py}" network.bind_host)
port=$(python3 "${config_py}" llm.port)
model_dir=$(python3 "${config_py}" llm.model_dir --resolve-path)

conda activate "${conda_env}"
export CUDA_VISIBLE_DEVICES="${gpu}"
cd "${root_dir}/modules/qwen_llm"
python llm_server.py \
    --host "${host}" \
    --port "${port}" \
    --model_dir "${model_dir}"
