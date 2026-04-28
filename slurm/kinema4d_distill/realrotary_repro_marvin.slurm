#!/bin/bash

#SBATCH --job-name=k4d_rrot_repro
#SBATCH --partition=sgpu_short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --chdir=/lustre/mlnvme/data/sazirar_hpc-hpc-cosmos-data-v2/contact_flow_v2_run/repo_kinema4d_distill
#SBATCH --output=/lustre/mlnvme/data/sazirar_hpc-hpc-cosmos-data-v2/contact_flow_v2_run/logs/k4d_realrotary_repro_%j.out
#SBATCH --error=/lustre/mlnvme/data/sazirar_hpc-hpc-cosmos-data-v2/contact_flow_v2_run/logs/k4d_realrotary_repro_%j.err

set -euo pipefail

RUN_ROOT=${CONTACTFLOW_RUN_ROOT:-/lustre/mlnvme/data/sazirar_hpc-hpc-cosmos-data-v2/contact_flow_v2_run}
KINEMA4D_VENDOR_ROOT=${KINEMA4D_VENDOR_ROOT:-${RUN_ROOT}/repo_kinema4d/vendors/Kinema4D}
SIF_PATH=${KINEMA4D_SIF_PATH:-${RUN_ROOT}/apptainer/pytorch-2.5-cuda124.sif}
HF_HOME_DIR=${KINEMA4D_HF_HOME:-${RUN_ROOT}/hf_cache}
PY_EXTRAS_DIR=${KINEMA4D_PY_EXTRAS_DIR:-${RUN_ROOT}/python_extras/kinema4d_realrotary_repro}

mkdir -p \
  "${RUN_ROOT}/logs" \
  "${HF_HOME_DIR}" \
  "${PY_EXTRAS_DIR}"

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-${RUN_ROOT}/apptainer_cache/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-${RUN_ROOT}/apptainer_cache/tmp}
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

REQUIRED_PATHS=(
  "${KINEMA4D_VENDOR_ROOT}/tests/test_realrotary_backward.py"
  "${KINEMA4D_VENDOR_ROOT}/scripts/run_realrotary_backward_tests.sh"
  "${SIF_PATH}"
)
for required_path in "${REQUIRED_PATHS[@]}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Missing required path: ${required_path}" >&2
    exit 1
  fi
done

echo "[$(date -Iseconds)] Kinema4D realrotary backward repro on Marvin sgpu_short"
echo "kinema4d_vendor_root=${KINEMA4D_VENDOR_ROOT}"
echo "sif_path=${SIF_PATH}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

apptainer exec --nv \
  --bind "${PY_EXTRAS_DIR}:/python_extras" \
  "${SIF_PATH}" \
  bash -lc "python -c \"import importlib.util, subprocess, sys; import pathlib; pathlib.Path('/python_extras').mkdir(parents=True, exist_ok=True); sys.exit(0) if importlib.util.find_spec('pytest') is not None else subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--target', '/python_extras', 'pytest'])\""

apptainer exec --nv \
  --bind "${KINEMA4D_VENDOR_ROOT}:/workspace" \
  --bind "${HF_HOME_DIR}:/huggingface_cache" \
  --bind "${PY_EXTRAS_DIR}:/python_extras" \
  "${SIF_PATH}" \
  env \
    PYTHONPATH=/python_extras:/workspace \
    PYTHONNOUSERSITE=1 \
    HF_HOME=/huggingface_cache \
    PATH_B_REAL_ROTARY=1 \
    PATH_B_ENABLE_CUDNN_SDP=1 \
    bash -lc "cd /workspace && bash scripts/run_realrotary_backward_tests.sh tests/test_realrotary_backward.py -q"
