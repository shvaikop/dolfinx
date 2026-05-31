#!/usr/bin/env bash

set -euo pipefail

# Mesh sizes to test
MESH_SIZES=(
  0.4
  0.3
  0.2
  0.15
  0.10
  0.07
  0.05
  0.03
  0.02
  0.01
)

# Where to save terminal logs
LOG_DIR="sweep_logs"
mkdir -p "${LOG_DIR}"

# Optional summary file
SUMMARY_FILE="${LOG_DIR}/summary.txt"
: > "${SUMMARY_FILE}"

for mesh_size in "${MESH_SIZES[@]}"; do
  # Convert 0.20 -> 0_20 for filenames
  mesh_tag="${mesh_size/./_}"

  basename="mesh_stokes_${mesh_tag}"
  output_dir="results-Stokes-${mesh_tag}"
  log_file="${LOG_DIR}/${basename}.log"

  echo "============================================================"
  echo "Running mesh_size=${mesh_size}"
  echo "basename=${basename}"
  echo "output_dir=${output_dir}"
  echo "log_file=${log_file}"
  echo "============================================================"

  {
    echo "============================================================"
    echo "mesh_size=${mesh_size}"
    echo "basename=${basename}"
    echo "output_dir=${output_dir}"
    echo "started=$(date)"
    echo "============================================================"

    python3 ./generate_mesh.py \
      --mesh-size "${mesh_size}" \
      --basename "${basename}"

    ./build/demo_stokes \
      "${basename}.xdmf" \
      Grid \
      "${output_dir}" \
      -pc_factor_mat_solver_type mumps

    echo "finished=$(date)"
  } 2>&1 | tee "${log_file}"

  {
    echo "mesh_size=${mesh_size}"
    echo "basename=${basename}"
    echo "output_dir=${output_dir}"
    echo "log_file=${log_file}"

    grep -E "Cells =|DOFs|Drag J_h|Primal solve time|Adjoint solve time" "${log_file}" || true

    echo ""
  } >> "${SUMMARY_FILE}"

done

echo "All runs completed."
echo "Logs saved in: ${LOG_DIR}"
echo "Summary saved in: ${SUMMARY_FILE}"