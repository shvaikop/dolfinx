#!/usr/bin/env bash

set -euo pipefail

# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------

MESH_DIR="meshes"
SWEEP_DIR="sweep_anisometric_1"
LOG_DIR="${SWEEP_DIR}/logs"
SUMMARY_FILE="${LOG_DIR}/summary.txt"

DEMO="./build/demo_stokes"
CONVERT="./convert_mesh.py"
GEO_FILE="./build/adapt_metric.geo"

GRID_NAME="Grid"

# These are passed to demo_stokes as:
#   argv[4] = refinement radius
#   argv[5] = refinement levels
#
# For anisotropic remeshing experiments, usually keep local DOLFINx refinement off.
LOCAL_REFINEMENT_RADIUS="0.1"
LOCAL_REFINEMENT_LEVELS="0"

MESH_TAGS=(
  0_4
  0_3
  0_2
  0_15
  0_10
  0_07
  0_05
  0_03
  0_02
  0_01
)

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

# -------------------------------------------------------------------------
# Main sweep
# -------------------------------------------------------------------------

for tag in "${MESH_TAGS[@]}"; do
  input_base="${MESH_DIR}/mesh_stokes_${tag}"
  input_xdmf="${input_base}.xdmf"
  metric_pos="${input_base}_metric.pos"

  remesh_base="${SWEEP_DIR}/mesh_stokes_${tag}_aniso"
  remesh_msh="${remesh_base}.msh"
  remesh_xdmf="${remesh_base}.xdmf"

  pre_output_dir="${SWEEP_DIR}/results_metric_source_${tag}"
  post_output_dir="${SWEEP_DIR}/results_aniso_${tag}"

  pre_log="${LOG_DIR}/mesh_stokes_${tag}_01_metric_generation.log"
  gmsh_log="${LOG_DIR}/mesh_stokes_${tag}_02_gmsh_remesh.log"
  convert_log="${LOG_DIR}/mesh_stokes_${tag}_03_convert.log"
  post_log="${LOG_DIR}/mesh_stokes_${tag}_04_aniso_solve.log"

  echo "============================================================"
  echo "Processing mesh tag: ${tag}"
  echo "Input mesh:          ${input_xdmf}"
  echo "Metric file:         ${metric_pos}"
  echo "Remeshed msh:        ${remesh_msh}"
  echo "Remeshed xdmf:       ${remesh_xdmf}"
  echo "============================================================"

  if [[ ! -f "${input_xdmf}" ]]; then
    echo "Warning: missing input mesh ${input_xdmf}; skipping."
    continue
  fi

  # -----------------------------------------------------------------------
  # 1. Run solver on the original mesh to generate Hessian metric .pos
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "STEP 1: metric generation solve"
    echo "input_xdmf=${input_xdmf}"
    echo "output_dir=${pre_output_dir}"
    echo "local_refinement_radius=${LOCAL_REFINEMENT_RADIUS}"
    echo "local_refinement_levels=${LOCAL_REFINEMENT_LEVELS}"
    echo "started=$(date)"
    echo "============================================================"

    "${DEMO}" \
      "${input_xdmf}" \
      "${GRID_NAME}" \
      "${pre_output_dir}" \
      "${LOCAL_REFINEMENT_RADIUS}" \
      "${LOCAL_REFINEMENT_LEVELS}" \
      -pc_factor_mat_solver_type mumps

    echo "finished=$(date)"
  } 2>&1 | tee "${pre_log}"

  if [[ ! -f "${metric_pos}" ]]; then
    echo "Error: expected metric file was not created: ${metric_pos}"
    exit 1
  fi

  # -----------------------------------------------------------------------
  # 2. Remesh with Gmsh using the generated metric
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "STEP 2: anisotropic Gmsh remeshing"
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
  # 3. Convert remeshed .msh to .xdmf/.h5
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "STEP 3: convert remeshed mesh to XDMF"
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
  # 4. Run solver on the anisotropically remeshed mesh
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "STEP 4: solve on anisotropic remeshed mesh"
    echo "remesh_xdmf=${remesh_xdmf}"
    echo "output_dir=${post_output_dir}"
    echo "local_refinement_radius=${LOCAL_REFINEMENT_RADIUS}"
    echo "local_refinement_levels=${LOCAL_REFINEMENT_LEVELS}"
    echo "started=$(date)"
    echo "============================================================"

    "${DEMO}" \
      "${remesh_xdmf}" \
      "${GRID_NAME}" \
      "${post_output_dir}" \
      "${LOCAL_REFINEMENT_RADIUS}" \
      "${LOCAL_REFINEMENT_LEVELS}" \
      -pc_factor_mat_solver_type mumps

    echo "finished=$(date)"
  } 2>&1 | tee "${post_log}"

  # -----------------------------------------------------------------------
  # 5. Append summary
  # -----------------------------------------------------------------------

  {
    echo "============================================================"
    echo "mesh_tag=${tag}"
    echo "input_xdmf=${input_xdmf}"
    echo "metric_pos=${metric_pos}"
    echo "remesh_msh=${remesh_msh}"
    echo "remesh_xdmf=${remesh_xdmf}"
    echo "pre_log=${pre_log}"
    echo "gmsh_log=${gmsh_log}"
    echo "convert_log=${convert_log}"
    echo "post_log=${post_log}"
    echo ""

    echo "[Original mesh / metric-generation solve]"
    grep -E "Cells =|DOFs|Drag J_h|Primal solve time|Adjoint solve time" "${pre_log}" || true
    echo ""

    echo "[Anisotropic remeshed solve]"
    grep -E "Cells =|DOFs|Drag J_h|Primal solve time|Adjoint solve time" "${post_log}" || true
    echo ""

  } >> "${SUMMARY_FILE}"

done

echo "All anisotropic remeshing runs completed."
echo "Sweep directory: ${SWEEP_DIR}"
echo "Logs:            ${LOG_DIR}"
echo "Summary:         ${SUMMARY_FILE}"
