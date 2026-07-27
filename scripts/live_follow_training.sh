#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_exe="${workspace_root}/env_isaaclab/bin/python"
default_run="${workspace_root}/logs/rsl_rl/dropbear_velocity/2026-07-26_23-50-25_converge_2k_std030_seed42"
run_dir="${1:-${default_run}}"
view_gpu="${DROPBEAR_VIEW_GPU:-1}"

if [[ ! -d "${run_dir}" ]]; then
    echo "Training run not found: ${run_dir}" >&2
    exit 1
fi

checkpoint="$(
    find "${run_dir}" -maxdepth 1 -type f -name 'model_*.pt' -printf '%f\n' \
        | sort -V \
        | tail -n 1
)"
if [[ -z "${checkpoint}" ]]; then
    echo "No model_*.pt checkpoints in ${run_dir}" >&2
    exit 1
fi

cd "${workspace_root}"
exec "${python_exe}" scripts/play_dropbear_live.py \
    --task Isaac-Dropbear-Velocity-Play-v0 \
    --checkpoint "${run_dir}/${checkpoint}" \
    --follow-checkpoints "${run_dir}" \
    --device "cuda:${view_gpu}" \
    --num_envs 1 \
    --disable_fabric \
    --viz none \
    --real-time
