#!/bin/bash
#SBATCH -p lrz-hgx-h100-94x4
#SBATCH --gres=gpu:1
#SBATCH -t 34:00:00
#SBATCH -o /dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/logs/crosscode/fp12/fp12_%j.out
#SBATCH -e /dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/logs/crosscode/fp12/fp12_%j.err

# FP-12: one job trains either the per-layer SAEs of LAYERS (KIND=sae) or the chunk_00 crosscoder
# (KIND=crosscoder), each with its own base seed SEED. The seed rule sae_init_seed in
# crosscode/trainers/topk_layerwise_sae/run.py gives every (replicate, layer) its own init
# stream, so a layer starts from the same weights in any job split and never from the
# crosscoder's stream.
#
# The 7 planned submits, from the worktree pinned to the pushed commit (mkdir -p <logs>/crosscode/fp12
# first; export C=CODE_DIR=$HOME/code/crosscode-fp12; all take -t 34:00:00, the default above,
# except the seed-2 replicate which uses -t 28:00:00):
#   sbatch --export=ALL,$C,KIND=sae,SEED=1,LAYERS='1 2 3 4 5 6'       scripts/submit_fp12.sh
#   sbatch --export=ALL,$C,KIND=sae,SEED=1,LAYERS='7 8 9 10 11 12'    scripts/submit_fp12.sh
#   sbatch --export=ALL,$C,KIND=sae,SEED=1,LAYERS='13 14 15 16 17 18' scripts/submit_fp12.sh
#   sbatch --export=ALL,$C,KIND=sae,SEED=1,LAYERS='19 20 21 22 23 24' scripts/submit_fp12.sh
#   sbatch -t 28:00:00 --export=ALL,$C,KIND=sae,SEED=2,LAYERS='7 13 16 22' scripts/submit_fp12.sh
#   sbatch --export=ALL,$C,KIND=crosscoder,SEED=1                     scripts/submit_fp12.sh
#   sbatch --export=ALL,$C,KIND=crosscoder,SEED=2                     scripts/submit_fp12.sh
#
# CODE_DIR is the checkout to run (a git worktree of this branch). The job reuses the venv of
# the main checkout (VENV_DIR) read-only: it calls its python directly and never runs uv sync.
# The container is the one of the crosscoder training, so TF32 is the same.

set -euo pipefail

: "${KIND:?set KIND (sae|crosscoder) via --export=ALL,$C,KIND=<kind>}"
: "${SEED:?set SEED (integer) via --export=ALL,SEED=<n>}"
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then echo "ERROR: SEED must be an integer, got '${SEED}'"; exit 1; fi
if [ "${KIND}" = "sae" ]; then
  : "${LAYERS:?set LAYERS (space-separated block numbers) via --export=ALL,LAYERS='1 2 3 4 5 6'}"
  BASE_CONFIG="training_config_fp12_sae.yaml"
  TRAINER="crosscode/trainers/topk_layerwise_sae/run.py"
elif [ "${KIND}" = "crosscoder" ]; then
  if [ -n "${LAYERS:-}" ]; then echo "ERROR: LAYERS is only for KIND=sae"; exit 1; fi
  BASE_CONFIG="training_config_fp12_crosscoder.yaml"
  TRAINER="crosscode/trainers/topk_crosscoder/run.py"
else
  echo "ERROR: KIND must be sae or crosscoder, got '${KIND}'"; exit 1
fi

MAIN_DIR="/dss/dsshome1/08/ga25ley2/code/crosscode"
CODE_DIR="${CODE_DIR:-${MAIN_DIR}}"
VENV_DIR="${VENV_DIR:-${MAIN_DIR}/.venv}"
INTERPLM_DIR="/dss/dsshome1/08/ga25ley2/code/InterPLM"
DATA_DIR="/dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/data"
HF_HOME_HOST="/dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/hf_home"
MODEL_CHECKPOINTS_DIR="/dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/model_checkpoints"

MOUNTS="${CODE_DIR}:/workspace/crosscode,${VENV_DIR}:/workspace/venv,${DATA_DIR}:/workspace/data,${INTERPLM_DIR}:/workspace/InterPLM,${HF_HOME_HOST}:/workspace/hf_home,${MODEL_CHECKPOINTS_DIR}:/workspace/model_checkpoints"

export WANDB_API_KEY=$(cat "${MAIN_DIR}/wandb/api_key")
export HF_HOME="/workspace/hf_home"
export PYTHONPATH="/workspace/crosscode"
export PYTHONDONTWRITEBYTECODE=1 # keep the shared venv read-only (no __pycache__ writes)

echo "Starting FP-12 ${KIND} training (seed ${SEED}, config ${BASE_CONFIG}) on $(hostname) at $(date), commit $(git -C "${CODE_DIR}" rev-parse HEAD)"

# Command run INSIDE the container: write the per-job config from the base config, then train.
CONTAINER_CMD=$(cat <<EOF
set -euo pipefail
cd /workspace/crosscode
CFG=/tmp/fp12_${KIND}_seed${SEED}.yaml

/workspace/venv/bin/python - "\${CFG}" "${KIND}" "${SEED}" "${LAYERS:-}" "${BASE_CONFIG}" <<'PY'
import sys, yaml
out, kind, seed, layers, base_config = sys.argv[1:6]
cfg = yaml.safe_load(open(base_config))
cfg["seed"] = int(seed)
if kind == "sae":
    nums = [int(n) for n in layers.split()]
    cfg["hookpoints"] = [f"encoder.blocks.{n}.hook_resid_post" for n in nums]
    cfg["experiment_name"] = f"fp12_sae_l8192_k32_bs512_chunk0_seed{seed}_layers{nums[0]}-{nums[-1]}"
else:
    cfg["experiment_name"] = f"fp12_crosscoder_l8192_k32_bs512_chunk0_seed{seed}"
yaml.safe_dump(cfg, open(out, "w"))
print("wrote", out, "experiment_name=", cfg["experiment_name"], "seed=", cfg["seed"])
PY

/workspace/venv/bin/python ${TRAINER} "\${CFG}"
EOF
)

srun --container-image="nvcr.io/nvidia/pytorch:25.12-py3" \
     --container-mounts="${MOUNTS}" \
     --container-workdir="/workspace/crosscode" \
     bash -c "${CONTAINER_CMD}"
