#!/usr/bin/env bash

set -euo pipefail

# -------------------------------------------------------------------------
# Recursive anisotropic remeshing experiment
# -------------------------------------------------------------------------

START_TAG="0_4"
START_XDMF="meshes/mesh_stokes_${START_TAG}.xdmf"

SWEEP_DIR="sweep_anisometric_recursive"
LOG_DIR="${SWEEP_DIR}/logs"
SUMMARY_FILE="${LOG_DIR}/summary.txt"

DEMO="./build/demo_stokes"
CONVERT="./convert_mesh.py"
GEO_FILE="./build/adapt_metric.geo"

GRID_NAME="Grid"

# Disable local DOLFINx refinement inside demo_stokes.
# The mesh adaptation here is done by Gmsh anisotropic remeshing.
LOCAL_REFINEMENT_RADIUS="0.1"
LOCAL_REFINEMENT_LEVELS="0"

NUM_ITERATIONS=4

mkdir -p "${SWEEP_DIR}"
mkdir -p "${LOG_DIR}"

: > "${SUMMARY_FILE}"

# -------------------------------------------------------------------------
# Sanity checks
# -------------------------------------------------------------------------

if [[ ! -x "${DEMO}" ]]; then
  echo "Error: demo executable not found or not executable: ${DEMO}"
  exit 1
fi

if [[ ! -f "${CONVERT}" ]]; then
  echo "Error: convert script not found: ${CONVERT}"
  exit 1
fi

if [[ ! -f "${GEO_FILE}" ]]; then
  echo "Error: Gmsh .geo file not found: ${GEO_FILE}"
  exit 1
fi

if [[ ! -f "${START_XDMF}" ]]; then
  echo "Error: starting mesh not found: ${START_XDMF}"
  exit 1
fi

# -------------------------------------------------------------------------
# Initial mesh
# -------------------------------------------------------------------------

current_xdmf="${START_XDMF}"
current_label="mesh_stokes_${START_TAG}"

echo "Recursive anisotropic remeshing"
echo "Start mesh: ${current_xdmf}"
echo "Iterations: ${NUM_ITERATIONS}"
echo "Output dir: ${SWEEP_DIR}"
echo ""

# -------------------------------------------------------------------------
# Main recursive loop
# -------------------------------------------------------------------------

for iter in $(seq 1 "${NUM_ITERATIONS}"); do
  iter_tag="iter_${iter}"

  metric_output_dir="${SWEEP_DIR}/${iter_tag}_metric_source_results"
  aniso_output_dir="${SWEEP_DIR}/${iter_tag}_aniso_results"

  metric_log="${LOG_DIR}/${iter_tag}_01_metric_generation.log"
  gmsh_log="${LOG_DIR}/${iter_tag}_02_gmsh_remesh.log"
  convert_log="${LOG_DIR}/${iter_tag}_03_convert.log"
  solve_log="${LOG_DIR}/${iter_tag}_04_aniso_solve.log"

  remesh_base="${SWEEP_DIR}/mesh_stokes_${START_TAG}_aniso_${iter_tag}"
  remesh_msh="${remesh_base}.msh"
  remesh_xdmf="${remesh_base}.xdmf"

  # demo_stokes writes the metric next to the input mesh:
  #   <input stem>_metric.pos
  current_dir="$(dirname "${current_xdmf}")"
  current_stem="$(basename "${current_xdmf}" .xdmf)"
  metric_pos="${current_dir}/${current_stem}_metric.pos"

  echo "============================================================"
  echo "Iteration ${iter}"
  echo "Current mesh:     ${current_xdmf}"
  echo "Metric file:      ${metric_pos}"
  echo "Remeshed .msh:    ${remesh_msh}"
  echo "Remeshed .xdmf:   ${remesh_xdmf}"
  echo "============================================================"

  # -----------------------------------------------------------------------
  # 1. Solve on current mesh and generate Hessian metric
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "ITERATION ${iter} / STEP 1: metric generation solve"
    echo "current_xdmf=${current_xdmf}"
    echo "metric_pos=${metric_pos}"
    echo "output_dir=${metric_output_dir}"
    echo "local_refinement_radius=${LOCAL_REFINEMENT_RADIUS}"
    echo "local_refinement_levels=${LOCAL_REFINEMENT_LEVELS}"
    echo "started=$(date)"
    echo "============================================================"

    "${DEMO}" \
      "${current_xdmf}" \
      "${GRID_NAME}" \
      "${metric_output_dir}" \
      "${LOCAL_REFINEMENT_RADIUS}" \
      "${LOCAL_REFINEMENT_LEVELS}" \
      -pc_factor_mat_solver_type mumps

    echo "finished=$(date)"
  } 2>&1 | tee "${metric_log}"

  if [[ ! -f "${metric_pos}" ]]; then
    echo "Error: expected metric file was not created: ${metric_pos}"
    exit 1
  fi

  # -----------------------------------------------------------------------
  # 2. Gmsh anisotropic remeshing
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "ITERATION ${iter} / STEP 2: anisotropic Gmsh remeshing"
    echo "metric_pos=${metric_pos}"
    echo "geo_file=${GEO_FILE}"
    echo "remesh_msh=${remesh_msh}"
    echo "started=$(date)"
    echo "============================================================"

    gmsh \
      "${metric_pos}" \
      "${GEO_FILE}" \
      -2 \
      -o "${remesh_msh}"

    echo "finished=$(date)"
  } 2>&1 | tee "${gmsh_log}"

  if [[ ! -f "${remesh_msh}" ]]; then
    echo "Error: expected remeshed .msh file was not created: ${remesh_msh}"
    exit 1
  fi

  # -----------------------------------------------------------------------
  # 3. Convert .msh to .xdmf/.h5
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "ITERATION ${iter} / STEP 3: convert remeshed mesh"
    echo "mesh_filename=${remesh_msh}"
    echo "output_base_filename=${remesh_base}"
    echo "started=$(date)"
    echo "============================================================"

    python3 "${CONVERT}" \
      --mesh-filename "${remesh_msh}" \
      --output-base-filename "${remesh_base}"

    echo "finished=$(date)"
  } 2>&1 | tee "${convert_log}"

  if [[ ! -f "${remesh_xdmf}" ]]; then
    echo "Error: expected converted .xdmf file was not created: ${remesh_xdmf}"
    exit 1
  fi

  # -----------------------------------------------------------------------
  # 4. Solve on remeshed mesh and record result after this iteration
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "ITERATION ${iter} / STEP 4: solve on anisotropic remeshed mesh"
    echo "remesh_xdmf=${remesh_xdmf}"
    echo "output_dir=${aniso_output_dir}"
    echo "local_refinement_radius=${LOCAL_REFINEMENT_RADIUS}"
    echo "local_refinement_levels=${LOCAL_REFINEMENT_LEVELS}"
    echo "started=$(date)"
    echo "============================================================"

    "${DEMO}" \
      "${remesh_xdmf}" \
      "${GRID_NAME}" \
      "${aniso_output_dir}" \
      "${LOCAL_REFINEMENT_RADIUS}" \
      "${LOCAL_REFINEMENT_LEVELS}" \
      -pc_factor_mat_solver_type mumps

    echo "finished=$(date)"
  } 2>&1 | tee "${solve_log}"

  # -----------------------------------------------------------------------
  # 5. Append summary
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "iteration=${iter}"
    echo "input_mesh=${current_xdmf}"
    echo "metric_pos=${metric_pos}"
    echo "remesh_msh=${remesh_msh}"
    echo "remesh_xdmf=${remesh_xdmf}"
    echo "metric_log=${metric_log}"
    echo "gmsh_log=${gmsh_log}"
    echo "convert_log=${convert_log}"
    echo "solve_log=${solve_log}"
    echo ""

    echo "[Metric-generation solve on input mesh]"
    grep -E "Cells =|DOFs|Drag J_h|Primal solve time|Adjoint solve time" "${metric_log}" || true
    echo ""

    echo "[Result after anisotropic remeshing iteration ${iter}]"
    grep -E "Cells =|DOFs|Drag J_h|Primal solve time|Adjoint solve time" "${solve_log}" || true
    echo ""

  } >> "${SUMMARY_FILE}"

  # The output mesh of this iteration becomes the input mesh of the next one.
  current_xdmf="${remesh_xdmf}"
  current_label="mesh_stokes_${START_TAG}_aniso_${iter_tag}"

done

echo "Recursive anisotropic remeshing completed."
echo "Results directory: ${SWEEP_DIR}"
echo "Logs directory:    ${LOG_DIR}"
echo "Summary file:      ${SUMMARY_FILE}"

