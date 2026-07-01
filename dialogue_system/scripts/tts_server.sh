#!/bin/bash
set -e

# 在脚本中正确启用 `conda activate`：必须 source conda.sh，而不是 ~/.bashrc
# 因为非交互式 shell 下 ~/.bashrc 通常会提前 return，导致 conda 函数未被注入。
if [ -z "${CONDA_EXE}" ]; then
    # 兜底：尝试常见的 conda 安装位置
    for _c in "$HOME/miniconda3/etc/profile.d/conda.sh" \
              "$HOME/anaconda3/etc/profile.d/conda.sh" \
              "/opt/conda/etc/profile.d/conda.sh" \
              "/usr/local/miniconda3/etc/profile.d/conda.sh"; do
        if [ -f "${_c}" ]; then
            # shellcheck disable=SC1090
            source "${_c}"
            break
        fi
    done
else
    # shellcheck disable=SC1091
    source "$(dirname "$(dirname "${CONDA_EXE}")")/etc/profile.d/conda.sh"
fi

script_dir=$(dirname "$(realpath "$0")")
root_dir=$(dirname "$script_dir")
config_py="${root_dir}/config/get_config.py"

backend=$(python3 "${config_py}" tts.backend)
host=$(python3 "${config_py}" network.bind_host)

if [ "${backend}" = "index_tts" ]; then
    conda_env=$(python3 "${config_py}" tts.index_tts.conda_env)
    gpu=$(python3 "${config_py}" tts.index_tts.gpu_id)
    port=$(python3 "${config_py}" tts.index_tts.port)
    model_dir=$(python3 "${config_py}" tts.index_tts.model_dir --resolve-path)
    conda activate "${conda_env}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    cd "${root_dir}/modules/index_tts_vllm"
    echo "Starting IndexTTS server on ${host}:${port}, GPU ${gpu}"
    python stream_api_server.py \
        --host "${host}" \
        --port "${port}" \
        --model_dir "${model_dir}"
    exit $?
fi

conda_env=$(python3 "${config_py}" tts.cosyvoice.conda_env)
gpu=$(python3 "${config_py}" tts.cosyvoice.gpu_id)
port=$(python3 "${config_py}" tts.cosyvoice.port)
model_dir=$(python3 "${config_py}" tts.cosyvoice.model_dir --resolve-path)
load_jit=$(python3 "${config_py}" tts.cosyvoice.load_jit)
load_trt=$(python3 "${config_py}" tts.cosyvoice.load_trt)
fp16=$(python3 "${config_py}" tts.cosyvoice.fp16)

conda activate "${conda_env}"
export CUDA_VISIBLE_DEVICES="${gpu}"
cd "${root_dir}/modules/CosyVoice/async_cosyvoice/runtime/async_grpc"

args=()
if [ "${load_jit}" = "True" ] || [ "${load_jit}" = "true" ]; then
    args+=(--load_jit)
fi
if [ "${load_trt}" = "True" ] || [ "${load_trt}" = "true" ]; then
    args+=(--load_trt)
fi
if [ "${fp16}" = "True" ] || [ "${fp16}" = "true" ]; then
    args+=(--fp16)
fi

echo "Starting CosyVoice TTS server on ${host}:${port}, GPU ${gpu}"
python server.py "${args[@]}" \
    --port "${port}" \
    --model_dir "${model_dir}"
