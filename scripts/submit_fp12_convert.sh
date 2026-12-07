#!/bin/bash
#SBATCH -p lrz-hgx-h100-94x4
#SBATCH --gres=gpu:1
#SBATCH -t 3:00:00
#SBATCH -o /dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/logs/crosscode/fp12/fp12_convert_%j.out
#SBATCH -e /dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/logs/crosscode/fp12/fp12_convert_%j.err

# FP-12: JumpReLU conversion of finished FP-12 dictionaries (paper repo, doc 12 § FP-12).
#
# The rule is the PP-06a conversion with the random calibration sample (doc 12 § The conversion
# with a random sample): one global theta for mean L0 = k = 32, 600 batches of 512 tokens, on the
# 2,000 random calibration proteins of pp06a_calibration_sample.py (seed 20261021). The first
# dictionary in DICTS embeds the proteins (--fasta); the others read the same activations, an SAE
# with --layer. Each output folder gets the layout of InterPLM/scripts/submit_convert_jumprelu.sh:
# ae.pt = model.pt, config.yaml, jumprelu_threshold.pt.
#
#   DICTS: space-separated checkpoint folders under model_checkpoints, each a final_epoch_* folder.
#   sbatch --export=ALL,DICTS="<dir1> <dir2> ..." scripts/submit_fp12_convert.sh

set -euo pipefail

: "${DICTS:?set DICTS (checkpoint folders under model_checkpoints)}"
OUT_NAME="${OUT_NAME:-jumprelu_global_2199187_randcal}"
FASTA="/workspace/data/pp06a/calibration_random/calibration_sequences.txt"

CONTAINER="/dss/dsshome1/08/ga25ley2/nvidia+pytorch+25.12-py3.sqsh"
INTERPLM_DIR="/dss/dsshome1/08/ga25ley2/code/InterPLM"
SCC_DIR="/dss/dsshome1/08/ga25ley2/code/sparse-crosscoders-prott5"
CROSSCODE_DIR="/dss/dsshome1/08/ga25ley2/code/crosscode"
CKPT_DIR="/dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/model_checkpoints"
HF_HOME_HOST="/dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/hf_home"
DATA_DIR="/dss/dssfs02/lwp-dss-0001/pn67na/pn67na-dss-0000/ga25ley2/data"
MOUNTS="${INTERPLM_DIR}:/workspace/InterPLM,${SCC_DIR}:/workspace/scc,${CROSSCODE_DIR}:/workspace/crosscode"
MOUNTS="${MOUNTS},${CKPT_DIR}:/workspace/model_checkpoints,${HF_HOME_HOST}:/workspace/hf_home,${DATA_DIR}:/workspace/data"
# Without this export, transformers downloads ProtT5 into ~/.cache in the 100 GB home (job 5989363 failed so).
export HF_HOME="/workspace/hf_home"

echo "FP-12 conversion on $(hostname) at $(date), converter commit $(git -C "${SCC_DIR}" rev-parse HEAD)"

# Check every input before the GPU work: the converter reads config.yaml, a training save has
# model_cfg.yaml (the same file, as in submit_convert_jumprelu.sh). Refuse to overwrite a conversion.
for D in ${DICTS}; do
  H="${CKPT_DIR}/${D}"
  [ -f "${H}/model.pt" ] || { echo "ERROR: no model.pt in ${H}" >&2; exit 1; }
  [ -e "$(dirname "${H}")/${OUT_NAME}/jumprelu_threshold.pt" ] && { echo "ERROR: $(dirname "${H}")/${OUT_NAME} exists" >&2; exit 1; }
  [ -f "${H}/config.yaml" ] || cp "${H}/model_cfg.yaml" "${H}/config.yaml"
done
[ -f "${DATA_DIR}/pp06a/calibration_random/calibration_sequences.txt" ] || { echo "ERROR: calibration file missing" >&2; exit 1; }

CALIB=""
for D in ${DICTS}; do
  OUT="/workspace/model_checkpoints/$(dirname "${D}")/${OUT_NAME}"
  LAYER=$(echo "${D}" | sed -nE 's/.*encoder\.blocks\.([0-9]+)\.hook_resid_post.*/\1/p')
  LAYER_ARG=""; [ -n "${LAYER}" ] && LAYER_ARG="--layer ${LAYER}"
  if [ -z "${CALIB}" ]; then SRC="--fasta ${FASTA}"; CALIB="${OUT}/_calib_acts"; else SRC="--activations ${CALIB}"; fi
  echo "== ${D} -> ${OUT} (${SRC} ${LAYER_ARG})"
  srun --container-image="${CONTAINER}" --container-mounts="${MOUNTS}" --container-workdir="/workspace/InterPLM" \
    bash -c "/workspace/InterPLM/.venv/bin/python /workspace/scc/convert_batchtopk_to_jumprelu.py \
      --crosscoder_dir /workspace/model_checkpoints/${D} --checkpoint model.pt ${SRC} ${LAYER_ARG} \
      --mode global --k 32 --batch_tokens 512 --max_batches 600 --out_dir ${OUT} --write_converted"
  HOST_OUT="${CKPT_DIR}${OUT#/workspace/model_checkpoints}"
  cp "${HOST_OUT}/converted/model.pt" "${HOST_OUT}/ae.pt"
  cp "${HOST_OUT}/converted/model.pt" "${HOST_OUT}/model.pt"
  cp "${HOST_OUT}/converted/config.yaml" "${HOST_OUT}/config.yaml"
  rm -rf "${HOST_OUT}/converted"
done

# The calibration activations are ProtT5 embeddings of the 2,000 proteins; nothing downstream reads them.
rm -rf "${CKPT_DIR}${CALIB#/workspace/model_checkpoints}"
echo "FP-12 conversion finished at $(date)"
