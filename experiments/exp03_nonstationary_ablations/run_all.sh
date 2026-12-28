#!/usr/bin/env bash
# Run all 3 stages of Experiment 03 with automatic multi-core parallelism.
#
# Auto-scaling defaults:
#   - Big server (>= 64 logical CPUs, e.g. 192-thread Xeon 8468):
#       WORKERS=24, THREADS=4  (96 physical cores, clean AVX-512 utilization!)
#   - Smaller workstation (< 64 logical CPUs, e.g. 16-thread laptop):
#       WORKERS=4,  THREADS=4  (16 threads)
#
# Usage:
#   # Full Experiment 03 run (resumable: skips any already-cached folds):
#   ./experiments/exp03_nonstationary_ablations/run_all.sh
#
#   # Crank parallelism even higher on the 192-thread Xeon (e.g. 32x4 or 48x3):
#   WORKERS=32 THREADS=4 ./experiments/exp03_nonstationary_ablations/run_all.sh
#
#   # Fast end-to-end check (2 theories, chronological split):
#   ./experiments/exp03_nonstationary_ablations/run_all.sh --quick

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON="${PROJECT_ROOT}/venv/bin/python"
LOG_DIR="${PROJECT_ROOT}/results/exp03_nonstationary_ablations"
LOG_REL="results/exp03_nonstationary_ablations/run_all_$(date +%Y%m%d_%H%M%S).log"
LOG_FILE="${PROJECT_ROOT}/${LOG_REL}"

mkdir -p "${LOG_DIR}"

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

# Thread caps for single-process steps (Stage 3 & child env inheritance)
export OPENBLAS_NUM_THREADS="${THREADS}"
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export NUMEXPR_NUM_THREADS="${THREADS}"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${THREADS}"
export MPLCONFIGDIR="/tmp/matplotlib_vargp"

QUICK_MODE=false
if [[ "${1:-}" == "--quick" ]]; then
  QUICK_MODE=true
fi

exec > >(tee -a "${LOG_FILE}") 2>&1

echo "================================================================"
echo "Experiment 03 Pipeline Started : $(date)"
echo "Detected Logical CPUs          : ${NCPUS}"
echo "Parallelism                    : ${WORKERS} workers x ${THREADS} BLAS/JAX threads"
echo "Mode                           : $([[ "${QUICK_MODE}" == true ]] && echo "QUICK" || echo "FULL")"
echo "Log File                       : ${LOG_REL}"
echo "================================================================"

cd "${PROJECT_ROOT}"

# Step 0: Optional BSkG4 fetch if missing (continues gracefully if offline)
if [[ ! -f "${PROJECT_ROOT}/data/raw/bskg4/2025-BSkG4.txt" ]]; then
  echo ""
  echo "[Step 0] BSkG4 not found locally; attempting download (optional)..."
  "${PYTHON}" data/fetch_data.py --only bskg4 || echo "[warn] Could not fetch BSkG4; continuing with local theories."
fi

if [[ "${QUICK_MODE}" == true ]]; then
  echo ""
  echo "[Stage 1/3] Running quick core test (ws4, hfb24 | chronological)..."
  "${PYTHON}" -u experiments/exp03_nonstationary_ablations/01_run_core_models.py \
    --workers "${WORKERS}" --threads "${THREADS}" \
    --theories ws4 hfb24 \
    --models S_iso S_aniso A_len A_amp A_both V AV H AH \
    --splits chronological

  echo ""
  echo "[Stage 2/3] Skipping Stage 2 sensitivity checks in --quick mode."
else
  echo ""
  echo "[Stage 1/3] Running full core models (hiding_cv + chronological, 63 parallel fold-jobs)..."
  "${PYTHON}" -u experiments/exp03_nonstationary_ablations/01_run_core_models.py \
    --workers "${WORKERS}" --threads "${THREADS}"

  echo ""
  echo "[Stage 2/3] Running Appendix sensitivity checks (kernels, datacut, convergence, 216 parallel fold-jobs)..."
  "${PYTHON}" -u experiments/exp03_nonstationary_ablations/02_run_sensitivity.py \
    --workers "${WORKERS}" --threads "${THREADS}" \
    --checks kernels datacut convergence
fi

echo ""
echo "[Stage 3/3] Aggregating metrics, chain-block bootstrap CIs, and plots..."
"${PYTHON}" -u experiments/exp03_nonstationary_ablations/03_analyze_and_plot.py

echo ""
echo "================================================================"
echo "Experiment 03 Pipeline Finished : $(date)"
echo "Report  : results/exp03_nonstationary_ablations/report.md"
echo "Figures : results/exp03_nonstationary_ablations/figures/"
echo "================================================================"
