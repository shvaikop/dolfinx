#!/usr/bin/env bash

set -euo pipefail

# Fixed mesh to reuse for all runs
MESH_FILE="mesh_stokes_0_15.xdmf"
GRID_NAME="Grid"

# Refinement parameters to test
REFINEMENT_RADII=(
  0.1
  0.2
  0.3
  0.5
  1.0
)

REFINEMENT_LEVELS=(
  1
  2
  3
)

# Where to save terminal logs
LOG_DIR="sweep_logs_refinement_mesh_0_15"
mkdir -p "${LOG_DIR}"

# Optional summary file
SUMMARY_FILE="${LOG_DIR}/summary.txt"
: > "${SUMMARY_FILE}"

for radius in "${REFINEMENT_RADII[@]}"; do
  for levels in "${REFINEMENT_LEVELS[@]}"; do
    # Convert 0.30 -> 0_30 for filenames
    radius_tag="${radius/./_}"

    run_tag="mesh_0_15_ref_radius_${radius_tag}_levels_${levels}"
    output_dir="results-Stokes-${run_tag}"
    log_file="${LOG_DIR}/${run_tag}.log"

    echo "============================================================"
    echo "Running fixed mesh=${MESH_FILE}"
    echo "refinement_radius=${radius}"
    echo "refinement_levels=${levels}"
    echo "output_dir=${output_dir}"
    echo "log_file=${log_file}"
    echo "============================================================"

    {
      echo "============================================================"
      echo "mesh_file=${MESH_FILE}"
      echo "grid_name=${GRID_NAME}"
      echo "refinement_radius=${radius}"
      echo "refinement_levels=${levels}"
      echo "output_dir=${output_dir}"
      echo "started=$(date)"
      echo "============================================================"

      ./build/demo_stokes \
        "${MESH_FILE}" \
        "${GRID_NAME}" \
        "${output_dir}" \
        "${radius}" \
        "${levels}" \
        -pc_factor_mat_solver_type mumps

      echo "finished=$(date)"
    } 2>&1 | tee "${log_file}"

    {
      echo "mesh_file=${MESH_FILE}"
      echo "grid_name=${GRID_NAME}"
      echo "refinement_radius=${radius}"
      echo "refinement_levels=${levels}"
      echo "output_dir=${output_dir}"
      echo "log_file=${log_file}"

      grep -E "Cells =|DOFs|Drag J_h|Primal solve time|Adjoint solve time" "${log_file}" || true

      echo ""
    } >> "${SUMMARY_FILE}"

  done
done

echo "All refinement sweep runs completed."
echo "Logs saved in: ${LOG_DIR}"
echo "Summary saved in: ${SUMMARY_FILE}"
