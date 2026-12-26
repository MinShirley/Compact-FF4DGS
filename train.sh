#!/usr/bin/env bash
set -euo pipefail

package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if ! python=$(command -v "${FF4DGS_PYTHON:-python}"); then
    printf 'Activate the FF4DGS environment or set FF4DGS_PYTHON.\n' >&2
    exit 1
fi

case "${1:-}" in
    stage1)
        stage=01_base_10000
        run_name=ff4dgs_ours_base_10000
        max_steps=10000
        seed=222246
        weights="$package/assets/checkpoints/nopo4d"
        ;;
    stage2)
        stage=02_finetune
        run_name=ff4dgs_ours_finetune
        max_steps=10000
        seed=111123
        weights=${FF4DGS_STAGE1_CHECKPOINT:-"$package/assets/trained/epoch_13-step_10000.ckpt"}
        if [[ -f "$weights" ]]; then
            weights=$(realpath -- "$weights")
        fi
        ;;
    *)
        printf 'Usage: %s {stage1|stage2} [--check-config] [Hydra overrides...]\n' "$0" >&2
        exit 2
        ;;
esac
shift
mode=train
if [[ "${1:-}" == --check-config ]]; then
    mode=check
    shift
fi

code="$package/stages/$stage/code"
stamp=$(date +%Y%m%d-%H%M%S)
run_dir="$package/runs/$stage/$stamp-$$"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 WANDB_MODE=offline
export FF4DGS_ROOT="$code" FF4DGS_CKPT_DIR="$package/assets/checkpoints"
export TORCH_HOME="$FF4DGS_CKPT_DIR/torch"
export XDG_CACHE_HOME="$package/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"

bin_dir=$(dirname -- "$(readlink -f -- "$python")")
export PATH="$bin_dir:$PATH"
if [[ -x "$bin_dir/nvcc" ]]; then
    export CUDA_HOME="$(dirname -- "$bin_dir")"
    export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
    export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ ! -r "$weights" ]]; then
    printf 'Missing training input %s\n' "$weights" >&2
    exit 1
fi

args=(
    "hydra.run.dir=$run_dir"
    "wandb.name=$run_name"
    "wandb.mode=offline"
    "trainer.max_steps=$max_steps"
    "seed=$seed"
    "checkpointing.load=$weights"
    "checkpointing.load_only_weights=true"
    "$@"
)
cd -- "$code"
if [[ "$mode" == check ]]; then
    exec "$python" ff4dgs/cli/train.py --cfg job "${args[@]}"
fi
printf 'Training output will be written to %s\n' "$run_dir"
exec "$python" -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
    ff4dgs/cli/train.py "${args[@]}"
