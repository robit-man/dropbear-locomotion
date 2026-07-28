#!/usr/bin/env bash
set -euo pipefail

# Continue the published v0.2.0 terrain-scan checkpoint on direction-aligned
# box obstacles. All leg-specific shaping is deliberately bilateral.
workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_exe="${DROPBEAR_PYTHON:-${workspace_root}/env_isaaclab/bin/python}"
train_gpu="${DROPBEAR_TRAIN_GPU:-0}"
train_gpu_count="${DROPBEAR_TRAIN_GPU_COUNT:-1}"
live_state="${DROPBEAR_LIVE_STATE:-/tmp/dropbear_training_live.json}"
warm_start_run="${workspace_root}/logs/rsl_rl/dropbear_velocity/stage66_warm_start"

if [[ ! -x "${python_exe}" ]]; then
    echo "Isaac Lab Python not found: ${python_exe}" >&2
    exit 1
fi

mkdir -p "${warm_start_run}"
install -m 0644 \
    "${workspace_root}/checkpoints/dropbear_locomotion_v0.2.0/model_10479.pt" \
    "${warm_start_run}/model_10479.pt"

cd "${workspace_root}"
export CUDA_VISIBLE_DEVICES="${train_gpu}"
distributed_args=()
launcher=("${python_exe}" -u)
if (( train_gpu_count > 1 )); then
    launcher+=(
        -m torch.distributed.run
        --nnodes=1
        "--nproc_per_node=${train_gpu_count}"
    )
    distributed_args+=(--distributed)
fi

exec "${launcher[@]}" scripts/train_dropbear.py \
    --task Isaac-Dropbear-Velocity-v0 \
    --headless \
    --device cuda:0 \
    --num_envs 512 \
    --seed 107 \
    --resume \
    --load_run stage66_warm_start \
    --checkpoint model_10479.pt \
    --max_iterations 200 \
    --save-interval 10 \
    --run_name stage66_directional_obstacles_symmetric020 \
    --live-preview-state "${live_state}" \
    "${distributed_args[@]}" \
    --actor-base-lin-vel \
    --com-control \
    --com-stand-height 1.052 \
    --com-height-delta 0 \
    --com-height-error-scale 0.03 \
    --com-vertical-velocity-error-scale 0.08 \
    --directional-obstacle-terrain \
    --directional-obstacle-speed 0.20 \
    --directional-turn-yaw-rate 0.20 \
    --disable-pushes \
    --reset-policy-joints-only \
    --reset-joint-position-range 1 1 \
    --reset-joint-velocity-range 0 0 \
    --stable-forward-weight 2 \
    --stable-forward-std 0.20 \
    --com-velocity-weight 12 \
    --com-planar-velocity-penalty-weight -40 \
    --com-planar-velocity-forward-scale 1 \
    --com-planar-velocity-lateral-scale 1 \
    --com-height-weight 1 \
    --com-velocity-xy-std 0.15 \
    --com-velocity-z-std 0.05 \
    --com-height-std 0.02 \
    --gait-period 0.55 \
    --torso-pendulum-weight -1 \
    --torso-pendulum-amplitude 0.035 \
    --torso-pendulum-std 0.08 \
    --torso-roll-bias-horizon 4 \
    --torso-roll-bias-std 0.04 \
    --torso-pendulum-warmup 1.2 \
    --contact-timing-penalty-weight -1.5 \
    --contact-timing-horizon 4 \
    --contact-timing-warmup 1.2 \
    --contact-min-air-time 0.06 \
    --contact-duty-std 0.12 \
    --contact-rate-std 0.45 \
    --contact-interval-std 0.08 \
    --contact-flight-time-std 0.06 \
    --foot-phase-velocity-weight 6 \
    --foot-phase-velocity-balance-mix 0 \
    --swing-foot-speed-factor 2 \
    --swing-foot-forward-std 0.25 \
    --swing-foot-lateral-std 0.20 \
    --alternating-knee-weight 20 \
    --knee-reference-speed 0.50 \
    --knee-stance-offset -0.25 \
    --knee-swing-bend-offset 0.35 \
    --knee-stance-std 0.12 \
    --knee-swing-std 0.14 \
    --knee-balance-mix 0.75 \
    --knee-swing-focus-mix 1 \
    --knee-left-weight 1 \
    --knee-right-weight 1 \
    --alternating-step-through-weight 30 \
    --step-reference-speed 0.50 \
    --step-length-at-reference 0.30 \
    --step-length-std 0.07 \
    --step-left-weight 1 \
    --step-right-weight 1 \
    --bilateral-step-progress-weight 10 \
    --bilateral-min-pass-distance 0.04 \
    --bilateral-min-swing-bend 0.08 \
    --feet-self-interaction-penalty-weight -200 \
    --feet-min-distance 0.14 \
    --feet-min-lateral-separation 0.08 \
    --feet-overlap-termination-distance 0 \
    --feet-overlap-termination-lateral-separation 0 \
    --feet-approach-penalty-weight -12 \
    --feet-approach-distance 0.20 \
    --feet-approach-lateral-separation 0.14 \
    --feet-closing-speed-scale 0.20 \
    --feet-touchdown-clearance-weight 8 \
    --feet-late-swing-phase-start 0.80 \
    --feet-touchdown-distance 0.16 \
    --feet-touchdown-lateral-separation 0.10 \
    --feet-touchdown-distance-std 0.05 \
    --feet-touchdown-lateral-std 0.04 \
    --learning-rate 3e-6 \
    --ppo-schedule fixed \
    --entropy-coef 0.001 \
    --desired-kl 0.01
