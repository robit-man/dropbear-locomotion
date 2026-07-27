#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_exe="${workspace_root}/env_isaaclab/bin/python"

if (( $# < 3 )); then
    echo "Usage: $0 GPU_INDEX SOURCE_RUN_DIR RUN_NAME [extra trainer args...]" >&2
    exit 2
fi

gpu_index="$1"
source_run="$(realpath "$2")"
run_name="$3"
shift 3
num_envs="${DROPBEAR_NUM_ENVS:-2048}"

if [[ ! "${gpu_index}" =~ ^[012]$ ]]; then
    echo "GPU_INDEX must name an A100: 0, 1, or 2" >&2
    exit 2
fi
if [[ ! -d "${source_run}" ]]; then
    echo "Source run not found: ${source_run}" >&2
    exit 1
fi

checkpoint="$(
    find "${source_run}" -maxdepth 1 -type f -name 'model_*.pt' -printf '%f\n' \
        | sort -V \
        | tail -n 1
)"
if [[ -z "${checkpoint}" ]]; then
    echo "No model_*.pt checkpoint in ${source_run}" >&2
    exit 1
fi

iteration="${checkpoint#model_}"
iteration="${iteration%.pt}"
remaining_iterations="$((50000 - iteration))"
if (( remaining_iterations <= 0 )); then
    echo "${checkpoint} is already at or beyond iteration 50000" >&2
    exit 0
fi

export CUDA_VISIBLE_DEVICES="${gpu_index}"
cd "${workspace_root}"

echo "[RESUME] ${checkpoint} from $(basename "${source_run}")"
echo "[RESUME] Preserving actor, critic, optimizer, and action std; ${remaining_iterations} iterations remain."

exec "${python_exe}" -u scripts/train_dropbear.py \
    --task Isaac-Dropbear-Velocity-v0 \
    --headless \
    --device cuda:0 \
    --num_envs "${num_envs}" \
    --resume \
    --load_run "$(basename "${source_run}")" \
    --checkpoint "${checkpoint}" \
    --max_iterations "${remaining_iterations}" \
    --run_name "${run_name}" \
    "$@"
