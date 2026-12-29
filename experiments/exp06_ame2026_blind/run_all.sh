#!/usr/bin/env bash
# =============================================================================
# Experiment 06: Prospective AME2020 -> AME2026 Blind Evaluation Runner
#
# Usage:
#   bash ./experiments/exp06_ame2026_blind/run_all.sh                 # Full (all 9 models x 6 theories + unseal)
#   bash ./experiments/exp06_ame2026_blind/run_all.sh --primary-only  # Fast S_aniso vs A_both only (~30s)
#   bash ./experiments/exp06_ame2026_blind/run_all.sh --freeze-only   # Stage 1 seal only (do NOT read AME2026)
#   WORKERS=6 THREADS=8 bash ./experiments/exp06_ame2026_blind/run_all.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

PRIMARY_ONLY=0
FREEZE_ONLY=0
FORCE_FLAG=""
for arg in "$@"; do
  case "${arg}" in
    --primary-only) PRIMARY_ONLY=1 ;;
    --freeze-only)  FREEZE_ONLY=1 ;;
    --force)        FORCE_FLAG="--force" ;;
    *) echo "Unknown argument: ${arg}"; exit 1 ;;
  esac
done

NCPU="$(nproc 2>/dev/null || echo 8)"
if [[ -z "${WORKERS:-}" ]]; then
  if (( NCPU >= 48 )); then
    WORKERS=6
    THREADS="${THREADS:-8}"
  elif (( NCPU >= 16 )); then
    WORKERS=4
    THREADS="${THREADS:-4}"
  else
    WORKERS=2
    THREADS="${THREADS:-4}"
  fi
else
  THREADS="${THREADS:-4}"
fi

if [[ -x "${PROJECT_ROOT}/venv/bin/python" ]]; then
  PYTHON="${PROJECT_ROOT}/venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  PYTHON="$(command -v python)"
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib_vargp}"
mkdir -p "${MPLCONFIGDIR}" "results/exp06_ame2026_blind"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_REL="results/exp06_ame2026_blind/run_all_${STAMP}.log"

{
  echo "================================================================"
  echo "Experiment 06 Pipeline Started : $(date)"
  echo "Detected Logical CPUs          : ${NCPU}"
  echo "Parallelism                    : ${WORKERS} workers x ${THREADS} BLAS/JAX threads"
  echo "Mode                           : $( (( PRIMARY_ONLY )) && echo 'PRIMARY_ONLY' || echo 'ALL_9_MODELS' )$( (( FREEZE_ONLY )) && echo ' (FREEZE_ONLY)' || echo '' )"
  echo "Log File                       : ${LOG_REL}"
  echo "================================================================"
  echo ""

  echo "[Stage 1/2] Fitting AME2020 GPs and freezing SHA-256 sealed predictions..."
  STAGE1_ARGS=(--workers "${WORKERS}" --threads "${THREADS}")
  if (( PRIMARY_ONLY )); then
    STAGE1_ARGS+=(--primary-only)
  fi
  if [[ -n "${FORCE_FLAG}" ]]; then
    STAGE1_ARGS+=("${FORCE_FLAG}")
  fi
  "${PYTHON}" -u experiments/exp06_ame2026_blind/01_fit_and_freeze.py "${STAGE1_ARGS[@]}"
  echo ""

  if (( FREEZE_ONLY )); then
    echo "Stopped after Stage 1 (--freeze-only). AME2026 was NOT read."
  else
    echo "[Stage 2/2] Verifying SHA-256 seal, unsealing AME2026, and evaluating..."
    "${PYTHON}" -u experiments/exp06_ame2026_blind/02_unseal_and_evaluate.py --unseal-ame2026
    echo ""
  fi

  echo "================================================================"
  echo "Experiment 06 Pipeline Finished : $(date)"
  echo "Seal    : results/exp06_ame2026_blind/seal_manifest.json"
  if (( ! FREEZE_ONLY )); then
    echo "Report  : results/exp06_ame2026_blind/report.md"
    echo "Figures : results/exp06_ame2026_blind/figures/"
  fi
  echo "================================================================"
} 2>&1 | tee "${LOG_REL}"
