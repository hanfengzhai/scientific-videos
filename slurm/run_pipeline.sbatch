#!/bin/bash
#SBATCH --job-name=scivid
#SBATCH --output=scivid_%j.out
#SBATCH --error=scivid_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

if [[ -z "${PROJECT_YAML:-}" ]]; then
  echo "PROJECT_YAML is required" >&2
  exit 1
fi

if [[ ! -f "${PROJECT_YAML}" ]]; then
  echo "missing manifest: ${PROJECT_YAML}" >&2
  exit 1
fi

if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate scivid
fi

scivid build "${PROJECT_YAML}" --profile master
