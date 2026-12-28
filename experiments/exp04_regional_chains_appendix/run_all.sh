#!/usr/bin/env bash
# Run all 3 stages of Experiment 04 with automatic multi-core parallelism.
# Strictly uses relative paths in logs to maintain machine/user anonymity.
#
# Usage:
#   # Full Experiment 04 run (LCO + Iconic Chains + All Regional/Appendix Tables & Figures):
#   ./experiments/exp04_regional_chains_appendix/run_all.sh
#
#   # Instant analysis-only mode (<10s, zero GP fitting; uses existing exp03/core/ cache):
#   ./experiments/exp04_regional_chains_appendix/run_all.sh --analysis-only
#
#   # Custom parallelism on Xeon server:
#   WORKERS=32 THREADS=4 ./experiments/exp04_regional_chains_appendix/run_all.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON="${PROJECT_ROOT}/venv/bin/python"
LOG_REL="results/exp04_regional_chains_appendix/run_all_$(date +%Y%m%d_%H%M%S).log"
LOG_FILE="${PROJECT_ROOT}/${LOG_REL}"

mkdir -p "${PROJECT_ROOT}/results/exp04_regional_chains_appendix"

NCPUS="$(nproc)"
if [[ "${NCPUS}" -ge 64 ]]; then
  DEFAULT_WORKERS=24
  DEFAULT_THREADS=4
elif [[ "${NCPUS}" -ge 16 ]]; then
  DEFAULT_WORKERS=4
  DEFAULT_THREADS=4
else
  DEFAULT_WORKERS=2
  DEFAULT_THREADS=2
fi

WORKERS="${WORKERS:-${DEFAULT_WORKERS}}"
THREADS="${THREADS:-${DEFAULT_THREADS}}"

export OPENBLAS_NUM_THREADS="${THREADS}"
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export NUMEXPR_NUM_THREADS="${THREADS}"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${THREADS}"
export MPLCONFIGDIR="/tmp/matplotlib_vargp"

ANALYSIS_ONLY=false
if [[ "${1:-}" == "--analysis-only" ]]; then
  ANALYSIS_ONLY=true
fi

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "================================================================"
echo "Experiment 04 Pipeline Started : $(date)"
echo "Detected Logical CPUs          : ${NCPUS}"
echo "Parallelism                    : ${WORKERS} workers x ${THREADS} BLAS/JAX threads"
echo "Mode                           : $([[ "${ANALYSIS_ONLY}" == true ]] && echo "ANALYSIS-ONLY" || echo "FULL")"
echo "Log File                       : ${LOG_REL}"
echo "================================================================"

cd "${PROJECT_ROOT}"

if [[ "${ANALYSIS_ONLY}" == false ]]; then
  echo ""
  echo "[Stage 1/3] Running 10-fold interleaved Leave-Chain-Out (LCO) CV (60 fold-jobs)..."
  "${PYTHON}" -u experiments/exp04_regional_chains_appendix/01_run_lco.py \
    --workers "${WORKERS}" --threads "${THREADS}"

  echo ""
  echo "[Stage 2/3] Running iconic isotopic-chain slices (Ca, Sr, Sn, Dy, Pb)..."
  "${PYTHON}" -u experiments/exp04_regional_chains_appendix/02_run_chain_slices.py \
    --workers "${WORKERS}" --threads "${THREADS}"
fi

echo ""
echo "[Stage 3/3] Building regional tables, distance bins, tails, deformation check, LCO & figures..."
"${PYTHON}" -u experiments/exp04_regional_chains_appendix/03_analyze_and_plot.py

echo ""
echo "================================================================"
echo "Experiment 04 Pipeline Finished : $(date)"
echo "Report  : results/exp04_regional_chains_appendix/report.md"
echo "Figures : results/exp04_regional_chains_appendix/figures/"
echo "================================================================"
