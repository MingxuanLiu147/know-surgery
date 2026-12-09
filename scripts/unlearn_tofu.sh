#!/usr/bin/env bash
set -euo pipefail

# TOFU text unlearning baselines (forget10 / retain90 by default).
# Defaults to DRY_RUN=1 (preview Hydra config). Set DRY_RUN=0 MODE=preflight
# to inspect inputs/review_hash, or supply REVIEWED_CONFIG for a single run.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if command -v know-surgery >/dev/null 2>&1; then
  CLI=(know-surgery)
else
  CLI=(env "PYTHONPATH=${ROOT_DIR}/src" "${PYTHON:-python}" -m know_surgery.cli)
fi

DRY_RUN="${DRY_RUN:-1}"
MODE="${MODE:-preview}"
FORGET_SPLIT="${FORGET_SPLIT:-forget10}"
RETAIN_SPLIT="${RETAIN_SPLIT:-retain90}"
METHODS=(GradAscent GradDiff NPO SimNPO RMU)

for method in "${METHODS[@]}"; do
  cmd=(
    "${CLI[@]}"
    "operation=unlearning"
    "experiment=unlearn/tofu/default"
    "trainer=${method}"
    "forget_split=${FORGET_SPLIT}"
    "retain_split=${RETAIN_SPLIT}"
    "task_name=tofu_${FORGET_SPLIT}_${method}"
  )
  if [[ -n "${MODEL_PATH:-}" ]]; then
    cmd+=("model_path=${MODEL_PATH}")
  fi
  if [[ "${DRY_RUN}" != "0" ]]; then
    echo "+ ${cmd[*]} --cfg job"
    "${cmd[@]}" --cfg job >/dev/null
  elif [[ "${MODE}" == "preflight" ]]; then
    echo "+ ${cmd[*]} --preflight"
    "${cmd[@]}" --preflight
  elif [[ -n "${REVIEWED_CONFIG:-}" ]]; then
    "${cmd[@]}" --reviewed-config "${REVIEWED_CONFIG}"
  else
    echo "Set MODE=preflight or REVIEWED_CONFIG=<hash> with DRY_RUN=0." >&2
    exit 2
  fi
done
