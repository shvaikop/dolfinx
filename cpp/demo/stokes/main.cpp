#include "stokes.h"

#include <algorithm>
#include <basix/finite-element.h>
#include <cmath>
#include <dolfinx.h>
#include <dolfinx/fem/Constant.h>
#include <dolfinx/fem/petsc.h>
#include <dolfinx/io/XDMFFile.h>
#include <dolfinx/la/petsc.h>
#include <dolfinx/refinement/refine.h>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <petscksp.h>
#include <petscmat.h>
#include <petscsys.h>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <chrono>

#include <fstream>
#include <iomanip>

#include <array>
#include <stdexcept>

using namespace dolfinx;

using T = PetscScalar;
using U = typename dolfinx::scalar_value_t<T>;

using Clock = std::chrono::high_resolution_clock;

double elapsed_seconds(const Clock::time_point& start,
                       const Clock::time_point& end)
{
    return std::chrono::duration<double>(end - start).count();
}

struct CellMetric {
	double lambda1 = 0.0;
	double lambda2 = 0.0;

	std::array<double, 2> dir_strong = {1.0, 0.0};
	std::array<double, 2> dir_weak = {0.0, 1.0};

	double anis_ratio = 1.0;
};

struct MetricTensor2D {
	double m11 = 1.0;
	double m12 = 0.0;
	double m22 = 1.0;
};

inline std::array<double, 2> eigenvector_symmetric_2x2(double a, double b, double d, double lambda) {
	// Matrix:
	// [a b]
	// [b d]
	//
	// One eigenvector is [b, lambda - a].
	double vx = b;
	double vy = lambda - a;

	const double n = std::sqrt(vx * vx + vy * vy);

	if (n > 1.0e-14)
		return {vx / n, vy / n};

	// Diagonal or near-diagonal fallback.
	if (std::abs(a - lambda) < std::abs(d - lambda))
		return {1.0, 0.0};

	return {0.0, 1.0};
}

inline CellMetric compute_metric_from_hessian(double H00, double H01, double H10, double H11) {
	// Symmetrize, matching the Python code:
	//
	// Hmat = 0.5 * (Hmat + Hmat.T)
	const double a = H00;
	const double b = 0.5 * (H01 + H10);
	const double d = H11;

	const double tr_half = 0.5 * (a + d);
	const double diff_half = 0.5 * (a - d);
	const double rad = std::sqrt(diff_half * diff_half + b * b);

	double lam_plus = tr_half + rad;
	double lam_minus = tr_half - rad;

	auto e_plus = eigenvector_symmetric_2x2(a, b, d, lam_plus);
	auto e_minus = eigenvector_symmetric_2x2(a, b, d, lam_minus);

	CellMetric m;

	// Sort by absolute curvature magnitude, descending.
	if (std::abs(lam_plus) >= std::abs(lam_minus)) {
		m.lambda1 = lam_plus;
		m.lambda2 = lam_minus;
		m.dir_strong = e_plus;
		m.dir_weak = e_minus;
	} else {
		m.lambda1 = lam_minus;
		m.lambda2 = lam_plus;
		m.dir_strong = e_minus;
		m.dir_weak = e_plus;
	}

	m.anis_ratio = std::sqrt((std::abs(m.lambda1) + 1.0e-12) / (std::abs(m.lambda2) + 1.0e-12));

	return m;
}

MetricTensor2D metric_from_hessian_metric(const CellMetric &c, double h_min, double h_max, double scale,
										  double max_anisotropy) {
	if (!(h_min > 0.0) || !(h_max > h_min) || !(scale > 0.0) || !(max_anisotropy >= 1.0)) {
		throw std::runtime_error("Invalid metric parameters");
	}

	constexpr double eps = 1.0e-12;

	double e1x = c.dir_strong[0];
	double e1y = c.dir_strong[1];

	const double enorm = std::sqrt(e1x * e1x + e1y * e1y);

	if (!std::isfinite(enorm) || enorm < 1.0e-14) {
		e1x = 1.0;
		e1y = 0.0;
	} else {
		e1x /= enorm;
		e1y /= enorm;
	}

	// Perpendicular direction.
	const double e2x = -e1y;
	const double e2y = e1x;

	const double k1 = std::isfinite(c.lambda1) ? std::abs(c.lambda1) : 0.0;
	const double k2 = std::isfinite(c.lambda2) ? std::abs(c.lambda2) : 0.0;

	double h1 = scale / std::sqrt(k1 + eps);
	double h2 = scale / std::sqrt(k2 + eps);

	h1 = std::clamp(h1, h_min, h_max);
	h2 = std::clamp(h2, h_min, h_max);

	// Limit anisotropy h_large / h_small.
	if (h1 > h2 * max_anisotropy)
		h1 = h2 * max_anisotropy;

	if (h2 > h1 * max_anisotropy)
		h2 = h1 * max_anisotropy;

	// Clamp again after anisotropy limiting.
	h1 = std::clamp(h1, h_min, h_max);
	h2 = std::clamp(h2, h_min, h_max);

	const double mu1 = 1.0 / (h1 * h1);
	const double mu2 = 1.0 / (h2 * h2);

	MetricTensor2D M;

	M.m11 = mu1 * e1x * e1x + mu2 * e2x * e2x;
	M.m12 = mu1 * e1x * e1y + mu2 * e2x * e2y;
	M.m22 = mu1 * e1y * e1y + mu2 * e2y * e2y;

	const double det = M.m11 * M.m22 - M.m12 * M.m12;

	// Final repair: fall back to isotropic metric if anything is invalid.
	if (!std::isfinite(M.m11) || !std::isfinite(M.m12) || !std::isfinite(M.m22) || M.m11 <= 0.0 || M.m22 <= 0.0 ||
		det <= 0.0) {
		const double h = h_max;
		const double mu = 1.0 / (h * h);

		M.m11 = mu;
		M.m12 = 0.0;
		M.m22 = mu;
	}

	return M;
}

template <std::floating_point X>
void write_gmsh_metric_pos(std::shared_ptr<dolfinx::mesh::Mesh<X>> mesh, std::span<const MetricTensor2D> metrics,
						   const std::string &filename) {
	// This writer is intended for serial runs.
	// In parallel, each rank owns only part of the mesh, so you would need
	// to gather cells/metrics on rank 0 or write one file per rank.
	int mpi_size = 1;
	MPI_Comm_size(mesh->comm(), &mpi_size);

	if (mpi_size != 1) {
		throw std::runtime_error("write_gmsh_metric_pos currently supports serial runs only.");
	}

	auto topology = mesh->topology_mutable();
	const int tdim = topology->dim();

	if (tdim != 2)
		throw std::runtime_error("write_gmsh_metric_pos expects a 2D mesh.");

	const auto cell_map = topology->index_map(tdim);
	const std::int32_t num_owned_cells = cell_map->size_local();

	if (static_cast<std::int32_t>(metrics.size()) < num_owned_cells)
		throw std::runtime_error("Not enough metric tensors.");

	const std::span<const X> x = mesh->geometry().x();
	const auto &geom_dofmap = mesh->geometry().dofmap();

	const std::size_t num_geom_dofs_per_cell = geom_dofmap.extent(1);

	if (num_geom_dofs_per_cell < 3)
		throw std::runtime_error("Expected at least 3 geometry dofs per triangle.");

	// Infer coordinate stride directly from the geometry dofmap and x array.
	// This avoids assuming that mesh->geometry().dim() equals the storage stride.
	std::int32_t max_gdof = -1;

	for (std::int32_t cell = 0; cell < num_owned_cells; ++cell) {
		for (std::size_t j = 0; j < num_geom_dofs_per_cell; ++j) {
			max_gdof = std::max<std::int32_t>(max_gdof, geom_dofmap(cell, j));
		}
	}

	if (max_gdof < 0)
		throw std::runtime_error("Could not infer geometry dof count.");

	const std::size_t num_geometry_points = static_cast<std::size_t>(max_gdof) + 1;

	if (x.size() % num_geometry_points != 0) {
		throw std::runtime_error("geometry().x() size is not divisible by number of geometry dofs.");
	}

	const std::size_t coord_stride = x.size() / num_geometry_points;

	if (coord_stride < 2)
		throw std::runtime_error("Expected at least x/y coordinates.");

	if (dolfinx::MPI::rank(mesh->comm()) == 0) {
		std::cout << "Gmsh metric writer:\n";
		std::cout << "  num_owned_cells     = " << num_owned_cells << "\n";
		std::cout << "  geometry dofs/cell  = " << num_geom_dofs_per_cell << "\n";
		std::cout << "  num_geometry_points = " << num_geometry_points << "\n";
		std::cout << "  x.size()            = " << x.size() << "\n";
		std::cout << "  inferred stride     = " << coord_stride << "\n";
	}

	auto point_xy = [&](std::int32_t gdof) -> std::array<double, 2> {
		const std::size_t i = static_cast<std::size_t>(gdof) * coord_stride;

		return {static_cast<double>(x[i + 0]), static_cast<double>(x[i + 1])};
	};

	std::ofstream out(filename);

	if (!out)
		throw std::runtime_error("Could not open metric output file: " + filename);

	out << std::setprecision(17);
	out << "View \"metric\" {\n";

	auto write_tensor = [&](const MetricTensor2D &M) {
		// 3x3 row-major tensor:
		//
		// [m11 m12 0
		//  m12 m22 0
		//  0   0   1]
		out << M.m11 << "," << M.m12 << "," << 0.0 << "," << M.m12 << "," << M.m22 << "," << 0.0 << "," << 0.0 << ","
			<< 0.0 << "," << 1.0;
	};

	auto dist = [](const std::array<double, 2> &a, const std::array<double, 2> &b) {
		const double dx = a[0] - b[0];
		const double dy = a[1] - b[1];
		return std::sqrt(dx * dx + dy * dy);
	};

	for (std::int32_t cell = 0; cell < num_owned_cells; ++cell) {
		// For linear triangle geometry, local geometry dofs 0, 1, 2 are corners.
		const auto p0 = point_xy(geom_dofmap(cell, 0));
		const auto p1 = point_xy(geom_dofmap(cell, 1));
		const auto p2 = point_xy(geom_dofmap(cell, 2));

		if (dolfinx::MPI::rank(mesh->comm()) == 0 && cell < 10) {
			const double l01 = dist(p0, p1);
			const double l12 = dist(p1, p2);
			const double l20 = dist(p2, p0);

			std::cout << "metric.pos cell " << cell << " p0=(" << p0[0] << "," << p0[1] << ")" << " p1=(" << p1[0]
					  << "," << p1[1] << ")" << " p2=(" << p2[0] << "," << p2[1] << ")" << " edges=(" << l01 << ","
					  << l12 << "," << l20 << ")" << "\n";
		}

		const MetricTensor2D &M = metrics[cell];

		out << "TT(" << p0[0] << "," << p0[1] << ",0," << p1[0] << "," << p1[1] << ",0," << p2[0] << "," << p2[1]
			<< ",0" << "){";

		// Tensor values at the three triangle vertices.
		// For a cellwise constant metric, repeat the same tensor three times.
		write_tensor(M);
		out << ",";
		write_tensor(M);
		out << ",";
		write_tensor(M);

		out << "};\n";
	}

	out << "};\n";

	if (dolfinx::MPI::rank(mesh->comm()) == 0) {
		std::cout << "Wrote Gmsh metric field to " << filename << "\n";
	}
}

void print_metric_tensor_diagnostics(std::span<const MetricTensor2D> metrics) {
	long long bad = 0;
	long long nonfinite = 0;

	double min_m11 = std::numeric_limits<double>::infinity();
	double max_m11 = -std::numeric_limits<double>::infinity();

	double min_m22 = std::numeric_limits<double>::infinity();
	double max_m22 = -std::numeric_limits<double>::infinity();

	double min_det = std::numeric_limits<double>::infinity();
	double max_det = -std::numeric_limits<double>::infinity();

	for (const MetricTensor2D &M : metrics) {
		const double det = M.m11 * M.m22 - M.m12 * M.m12;

		if (!std::isfinite(M.m11) || !std::isfinite(M.m12) || !std::isfinite(M.m22) || !std::isfinite(det)) {
			++nonfinite;
			continue;
		}

		min_m11 = std::min(min_m11, M.m11);
		max_m11 = std::max(max_m11, M.m11);

		min_m22 = std::min(min_m22, M.m22);
		max_m22 = std::max(max_m22, M.m22);

		min_det = std::min(min_det, det);
		max_det = std::max(max_det, det);

		if (M.m11 <= 0.0 || M.m22 <= 0.0 || det <= 0.0)
			++bad;
	}

	if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0) {
		std::cout << "Gmsh metric diagnostics:\n";
		std::cout << "  count     = " << metrics.size() << "\n";
		std::cout << "  nonfinite = " << nonfinite << "\n";
		std::cout << "  non-SPD   = " << bad << "\n";
		std::cout << "  m11 range = [" << min_m11 << ", " << max_m11 << "]\n";
		std::cout << "  m22 range = [" << min_m22 << ", " << max_m22 << "]\n";
		std::cout << "  det range = [" << min_det << ", " << max_det << "]\n";
	}
}

template <typename T> void print_vector_diagnostics(std::span<const T> values, const std::string &name) {
	double local_min = std::numeric_limits<double>::infinity();
	double local_max = -std::numeric_limits<double>::infinity();

	long long local_total = static_cast<long long>(values.size());
	long long local_finite = 0;
	long long local_nan = 0;
	long long local_posinf = 0;
	long long local_neginf = 0;
	long long local_zero = 0;

	for (const auto &z : values) {
		const double v = std::real(z);

		if (std::isnan(v)) {
			++local_nan;
		} else if (std::isinf(v)) {
			if (v > 0.0)
				++local_posinf;
			else
				++local_neginf;
		} else {
			++local_finite;
			local_min = std::min(local_min, v);
			local_max = std::max(local_max, v);

			if (std::abs(v) < 1.0e-300)
				++local_zero;
		}
	}

	double global_min = local_min;
	double global_max = local_max;

	long long global_total = 0;
	long long global_finite = 0;
	long long global_nan = 0;
	long long global_posinf = 0;
	long long global_neginf = 0;
	long long global_zero = 0;

	MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
	MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

	MPI_Allreduce(&local_total, &global_total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(&local_finite, &global_finite, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(&local_nan, &global_nan, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(&local_posinf, &global_posinf, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(&local_neginf, &global_neginf, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(&local_zero, &global_zero, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

	if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0) {
		std::cout << name << " diagnostics:\n";
		std::cout << "  total  = " << global_total << "\n";
		std::cout << "  finite = " << global_finite << "\n";
		std::cout << "  zero   = " << global_zero << "\n";
		std::cout << "  nan    = " << global_nan << "\n";
		std::cout << "  +inf   = " << global_posinf << "\n";
		std::cout << "  -inf   = " << global_neginf << "\n";

		if (global_finite > 0)
			std::cout << "  finite range = [" << global_min << ", " << global_max << "]\n";
		else
			std::cout << "  finite range = <no finite values>\n";
	}
}

template <std::floating_point X>
std::shared_ptr<dolfinx::mesh::Mesh<X>> refine_around_circle(std::shared_ptr<dolfinx::mesh::Mesh<X>> msh, double xc,
															 double yc, double radius, int levels) {
	namespace dm = dolfinx::mesh;
	namespace dr = dolfinx::refinement;

	for (int level = 0; level < levels; ++level) {
		auto topology = msh->topology_mutable();
		const int tdim = topology->dim();

		// For triangles, edges are topological dimension 1.
		topology->create_entities(1);
		topology->create_connectivity(tdim, 1);
		topology->create_connectivity(1, tdim);

		const auto cell_map = topology->index_map(tdim);
		const std::int32_t num_owned_cells = cell_map->size_local();

		std::vector<std::int32_t> cells(num_owned_cells);
		std::iota(cells.begin(), cells.end(), 0);

		// Midpoints are returned row-major with shape (num_cells, 3).
		std::vector<X> midpoints = dm::compute_midpoints(*msh, tdim, cells);

		std::vector<std::int32_t> marked_cells;
		marked_cells.reserve(cells.size());

		const double r2 = radius * radius;

		for (std::size_t i = 0; i < cells.size(); ++i) {
			const double x = midpoints[3 * i + 0];
			const double y = midpoints[3 * i + 1];

			const double dx = x - xc;
			const double dy = y - yc;

			if (dx * dx + dy * dy < r2)
				marked_cells.push_back(cells[i]);
		}

		if (marked_cells.empty()) {
			if (dolfinx::MPI::rank(msh->comm()) == 0) {
				std::cout << "No cells marked for refinement at level " << level << "\n";
			}
			continue;
		}

		// DOLFINx refinement takes edges, so collect edges incident to marked cells.
		std::vector<std::int32_t> marked_edges = dm::compute_incident_entities(*topology, marked_cells, tdim, 1);

		std::ranges::sort(marked_edges);
		auto [unique_begin, unique_end] = std::ranges::unique(marked_edges);
		marked_edges.erase(unique_begin, unique_end);

		if (dolfinx::MPI::rank(msh->comm()) == 0) {
			std::cout << "Refinement level " << level << ": marked " << marked_cells.size() << " owned cells and "
					  << marked_edges.size() << " edges\n";
		}

		std::optional<std::span<const std::int32_t>> edge_span =
			std::span<const std::int32_t>(marked_edges.data(), marked_edges.size());

		auto [refined_mesh, parent_cell, parent_facet] =
			dr::refine(*msh, edge_span, dr::IdentityPartitionerPlaceholder(), dr::Option::parent_cell);

		msh = std::make_shared<dm::Mesh<X>>(std::move(refined_mesh));
	}

	return msh;
}

void solve_linear_system_checked(const fem::Form<T> &a, const fem::Form<T> &L, fem::Function<T> &x,
								 const std::string &label) {
	la::petsc::Matrix A(fem::petsc::create_matrix(a), false);

	la::Vector<T> b(L.function_spaces()[0]->dofmap()->index_map, L.function_spaces()[0]->dofmap()->index_map_bs());

	MatZeroEntries(A.mat());

	fem::assemble_matrix(la::petsc::Matrix::set_block_fn(A.mat(), ADD_VALUES), a, {});

	MatAssemblyBegin(A.mat(), MAT_FINAL_ASSEMBLY);
	MatAssemblyEnd(A.mat(), MAT_FINAL_ASSEMBLY);

	std::ranges::fill(b.array(), T(0));

	fem::assemble_vector(b.array(), L);
	b.scatter_rev(std::plus<T>());

	la::petsc::Vector _x(la::petsc::create_vector_wrap(*x.x()), false);
	la::petsc::Vector _b(la::petsc::create_vector_wrap(b), false);

	PetscReal bnorm = 0.0;
	VecNorm(_b.vec(), NORM_2, &bnorm);

	PetscBool missing_diag = PETSC_FALSE;
	PetscInt missing_row = -1;
	MatMissingDiagonal(A.mat(), &missing_diag, &missing_row);

	if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0) {
		std::cout << "[" << label << "] RHS norm = " << bnorm << "\n";

		if (missing_diag) {
			std::cout << "[" << label << "] WARNING: missing diagonal at row " << missing_row << "\n";
		}
	}

	KSP ksp;
	KSPCreate(MPI_COMM_WORLD, &ksp);
	KSPSetOperators(ksp, A.mat(), A.mat());

	KSPSetType(ksp, KSPPREONLY);

	PC pc;
	KSPGetPC(ksp, &pc);
	PCSetType(pc, PCLU);

	// if (label == "primal")
	// {
    //	KSPSetOptionsPrefix(ksp, "primal_");
	// }
	// else if (label == "adjoint")
	// {
    // 	KSPSetOptionsPrefix(ksp, "adj_");
	// }

	// KSPSetFromOptions(ksp);

	KSPSetFromOptions(ksp);

	KSPSolve(ksp, _b.vec(), _x.vec());

	KSPConvergedReason reason;
	KSPGetConvergedReason(ksp, &reason);

	PetscReal rnorm = 0.0;
	KSPGetResidualNorm(ksp, &rnorm);

	if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0) {
		std::cout << "[" << label << "] KSP reason = " << static_cast<int>(reason) << ", residual norm = " << rnorm
				  << "\n";
	}

	if (reason < 0) {
		KSPDestroy(&ksp);
		throw std::runtime_error("PETSc solve failed for system '" + label + "'");
	}

	KSPDestroy(&ksp);

	x.x()->scatter_fwd();
}

void solve_linear_system(const fem::Form<T> &a, const fem::Form<T> &L, fem::Function<T> &x) {
	la::petsc::Matrix A(fem::petsc::create_matrix(a), false);

	la::Vector<T> b(L.function_spaces()[0]->dofmap()->index_map, L.function_spaces()[0]->dofmap()->index_map_bs());

	MatZeroEntries(A.mat());

	fem::assemble_matrix(la::petsc::Matrix::set_block_fn(A.mat(), ADD_VALUES), a, {});

	MatAssemblyBegin(A.mat(), MAT_FINAL_ASSEMBLY);
	MatAssemblyEnd(A.mat(), MAT_FINAL_ASSEMBLY);

	std::ranges::fill(b.array(), T(0));

	fem::assemble_vector(b.array(), L);
	b.scatter_rev(std::plus<T>());

	la::petsc::KrylovSolver solver(MPI_COMM_WORLD);

	la::petsc::options::set("ksp_type", "preonly");
	la::petsc::options::set("pc_type", "lu");

	// Optional if PETSc has MUMPS:
	// la::petsc::options::set("pc_factor_mat_solver_type", "mumps");

	solver.set_from_options();
	solver.set_operator(A.mat());

	la::petsc::Vector _x(la::petsc::create_vector_wrap(*x.x()), false);
	la::petsc::Vector _b(la::petsc::create_vector_wrap(b), false);

	solver.solve(_x.vec(), _b.vec());

	x.x()->scatter_fwd();
}

template <typename T> void print_function_range(const dolfinx::fem::Function<T> &f, const std::string &name) {
	const auto &values = f.x()->array();

	double local_min = std::numeric_limits<double>::infinity();
	double local_max = -std::numeric_limits<double>::infinity();

	for (const auto &z : values) {
		const double v = std::real(z);
		local_min = std::min(local_min, v);
		local_max = std::max(local_max, v);
	}

	double global_min = 0.0;
	double global_max = 0.0;

	MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
	MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

	if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0) {
		std::cout << name << " range: [" << global_min << ", " << global_max << "]\n";
	}
}

int main(int argc, char *argv[]) {
	dolfinx::init_logging(argc, argv);
	PetscInitialize(&argc, &argv, nullptr, nullptr);

	{
		// -------------------------------------------------------------------------
		// Geometry constants: must match your Gmsh/meshio mesh
		// -------------------------------------------------------------------------
		constexpr double LX = 4.0;
		constexpr double LY = 4.0;

		// Default meshio XDMF grid name is normally "Grid".
		// If your file was written by DOLFINx and the grid name is "mesh",
		// run: ./demo_stokes stokes_drag_mesh.xdmf mess
		const std::string mesh_filename = argc > 1 ? std::string(argv[1]) : "stokes_drag_mesh.xdmf";

		const std::string grid_name = argc > 2 ? std::string(argv[2]) : "Grid";

		const std::string output_dir = argc > 3 ? std::string(argv[3]) : "results-Stokes";

		const double refinement_radius = argc > 4 ? std::stod(argv[4]) : 1.0;

		const int refinement_levels = argc > 5 ? std::stoi(argv[5]) : 1;

		std::cout << "Mesh file  = " << mesh_filename << "\n";
		std::cout << "Grid name  = " << grid_name << "\n";
		std::cout << "Output dir = " << output_dir << "\n";

		// -------------------------------------------------------------------------
		// Read XDMF mesh generated by your gmsh + meshio script
		// -------------------------------------------------------------------------
		io::XDMFFile xdmf(MPI_COMM_WORLD, mesh_filename, "r");

		auto [cell_type, cell_degree] = xdmf.read_cell_type(grid_name);

		auto cmap = fem::CoordinateElement<U>(cell_type, cell_degree, basix::element::lagrange_variant::unset);

		auto mesh = std::make_shared<mesh::Mesh<U>>(xdmf.read_mesh(cmap, mesh::GhostMode::shared_facet, grid_name));

		// Refine around the circular obstacle from your mesh script:
		// center = (1.0, 2.0), radius of refinement region = 1.0
		mesh = refine_around_circle<U>(mesh,
									   1.0, // circle center x
									   2.0, // circle center y
									   refinement_radius, // refinement radius
								   	   refinement_levels	// number of refinement levels
		);

		const int tdim_l = mesh->topology()->dim();

		const std::int64_t num_cells =
    		mesh->topology()->index_map(tdim_l)->size_global();

		std::cout << "Cells = " << num_cells << "\n";

		// Boundary integration over ds needs facet-to-cell connectivity.
		mesh->topology_mutable()->create_connectivity(1, 2);
		mesh->topology_mutable()->create_connectivity(2, 1);

		// -------------------------------------------------------------------------
		// Function spaces
		// -------------------------------------------------------------------------
		auto P1 = basix::create_element<U>(basix::element::family::P, basix::cell::type::triangle, 1,
										   basix::element::lagrange_variant::unset, basix::element::dpc_variant::unset,
										   false);

		auto P2 = basix::create_element<U>(basix::element::family::P, basix::cell::type::triangle, 2,
										   basix::element::lagrange_variant::unset, basix::element::dpc_variant::unset,
										   false);

		auto P3 = basix::create_element<U>(basix::element::family::P, basix::cell::type::triangle, 3,
										   basix::element::lagrange_variant::equispaced,
										   basix::element::dpc_variant::unset, false);

		// Primal spaces: P2 velocity, P1 pressure
		auto V_el = std::make_shared<fem::FiniteElement<U>>(P2, std::vector<std::size_t>{2});

		auto Q_el = std::make_shared<fem::FiniteElement<U>>(P1);

		std::vector<std::shared_ptr<const fem::FiniteElement<U>>> primal_sub_elements = {V_el, Q_el};

		auto W_el = std::make_shared<fem::FiniteElement<U>>(primal_sub_elements);

		auto V = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, V_el));

		auto Q = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, Q_el));

		auto W = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, W_el));

		// Adjoint spaces: P3 velocity, P2 pressure
		auto Va_el = std::make_shared<fem::FiniteElement<U>>(P3, std::vector<std::size_t>{2});

		auto Qa_el = std::make_shared<fem::FiniteElement<U>>(P2);

		std::vector<std::shared_ptr<const fem::FiniteElement<U>>> adjoint_sub_elements = {Va_el, Qa_el};

		auto Wa_el = std::make_shared<fem::FiniteElement<U>>(adjoint_sub_elements);

		auto Va = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, Va_el));

		auto Qa = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, Qa_el));

		auto Wa = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, Wa_el));

		// Print the number of DOF in each space
		const std::int64_t velocity_dofs = V->dofmap()->index_map->size_global() * V->dofmap()->index_map_bs();

		const std::int64_t pressure_dofs = Q->dofmap()->index_map->size_global() * Q->dofmap()->index_map_bs();

		const std::int64_t total_dofs = W->dofmap()->index_map->size_global() * W->dofmap()->index_map_bs();

		std::cout << "Velocity DOFs = " << velocity_dofs << "\n";
  		std::cout << "Pressure DOFs = " << pressure_dofs << "\n";
  		std::cout << "Total primal DOFs = " << total_dofs << "\n";

		const std::int64_t adj_velocity_dofs = Va->dofmap()->index_map->size_global() * Va->dofmap()->index_map_bs();

		const std::int64_t adj_pressure_difs = Qa->dofmap()->index_map->size_global() * Qa->dofmap()->index_map_bs();

		const std::int64_t adj_total_dofs = Wa->dofmap()->index_map->size_global() * Wa->dofmap()->index_map_bs();

		std::cout << "Adjoint Velocity DOFs = " << adj_velocity_dofs << "\n";
  		std::cout << "Adjoint Pressure DOFs = " << adj_pressure_difs << "\n";
  		std::cout << "Total adjoint DOFs = " << adj_total_dofs << "\n";

		// -------------------------------------------------------------------------
		// Spaces for Hessian-based drag metric
		//
		// PhiComp = CG3 scalar space
		// Tspace  = DG0 tensor space, shape 2x2
		// -------------------------------------------------------------------------

		auto PhiComp_el = std::make_shared<fem::FiniteElement<U>>(P3);

		auto PhiComp = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, PhiComp_el));

		auto DG0 = basix::create_element<U>(basix::element::family::P, basix::cell::type::triangle, 0,
											basix::element::lagrange_variant::unset, basix::element::dpc_variant::unset,
											true); // discontinuous

		auto T_el = std::make_shared<fem::FiniteElement<U>>(DG0, std::vector<std::size_t>{2, 2});

		auto Tspace = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, T_el));

		auto R_el = std::make_shared<fem::FiniteElement<U>>(DG0);

		auto Rspace = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, R_el));

		auto D_el = std::make_shared<fem::FiniteElement<U>>(DG0, std::vector<std::size_t>{2});

		auto Dspace = std::make_shared<fem::FunctionSpace<U>>(fem::create_functionspace<U>(mesh, D_el));

		// -------------------------------------------------------------------------
		// Coefficients
		// -------------------------------------------------------------------------
		auto f = std::make_shared<fem::Function<T>>(V);
		auto uin = std::make_shared<fem::Function<T>>(V);

		auto ib = std::make_shared<fem::Function<T>>(Q);
		auto wb = std::make_shared<fem::Function<T>>(Q);
		auto bb = std::make_shared<fem::Function<T>>(Q);

		auto psi1 = std::make_shared<fem::Function<T>>(Va);
		auto psi2 = std::make_shared<fem::Function<T>>(Qa);
		auto phi3 = std::make_shared<fem::Function<T>>(Va);

		auto C = std::make_shared<fem::Constant<T>>(1.0e3);

		// Body force f = (0, 0)
		f->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			const std::size_t n = x.extent(1);
			std::vector<T> values(2 * n, T(0));
			return {values, {2, n}};
		});

		// Parabolic inflow for H = 4:
		//
		// uin_x = 4 * y * (H - y) / H^2
		// uin_y = 0
		uin->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			constexpr double H = 4.0;

			const std::size_t n = x.extent(1);
			std::vector<T> values(2 * n, T(0));

			for (std::size_t p = 0; p < n; ++p) {
				const auto y = x(1, p);
				values[p] = 4.0 * y * (H - y) / (H * H);
				values[n + p] = 0.0;
			}

			return {values, {2, n}};
		});

		// ib = 1 on inflow x = 0, otherwise 0
		ib->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			constexpr double XMIN = 0.0;
			constexpr double eps = 1.0e-10;

			const std::size_t n = x.extent(1);
			std::vector<T> values(n, T(0));

			for (std::size_t p = 0; p < n; ++p) {
				const double x0 = x(0, p);
				values[p] = std::abs(x0 - XMIN) < eps ? T(1) : T(0);
			}

			return {values, {n}};
		});

		// wb = 1 only on top and bottom walls, y = 0 or y = H.
		// Important: this should NOT include the obstacle boundary.
		wb->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			constexpr double YMIN = 0.0;
			constexpr double YMAX = 4.0;
			constexpr double eps = 1.0e-10;

			const std::size_t n = x.extent(1);
			std::vector<T> values(n, T(0));

			for (std::size_t p = 0; p < n; ++p) {
				const double y = x(1, p);

				values[p] = (std::abs(y - YMIN) < eps || std::abs(y - YMAX) < eps) ? T(1) : T(0);
			}

			return {values, {n}};
		});

		// bb = 1 on the obstacle/body boundary.
		// Since bb is only used inside ds, this means:
		// exterior boundary but not x=0, x=L, y=0, y=H.
		//
		// This matches the original Python expression:
		//
		// x[0] > XMIN + DOLFIN_EPS && x[0] < XMAX - DOLFIN_EPS &&
		// x[1] > YMIN + DOLFIN_EPS && x[1] < YMAX - DOLFIN_EPS
		bb->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			constexpr double XMIN = 0.0;
			constexpr double XMAX = 4.0;
			constexpr double YMIN = 0.0;
			constexpr double YMAX = 4.0;
			constexpr double eps = 1.0e-10;

			const std::size_t n = x.extent(1);
			std::vector<T> values(n, T(0));

			for (std::size_t p = 0; p < n; ++p) {
				const double x0 = x(0, p);
				const double y = x(1, p);

				values[p] = (x0 > XMIN + eps && x0 < XMAX - eps && y > YMIN + eps && y < YMAX - eps) ? T(1) : T(0);
			}

			return {values, {n}};
		});

		// psi1 = (0, 0)
		psi1->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			const std::size_t n = x.extent(1);
			std::vector<T> values(2 * n, T(0));
			return {values, {2, n}};
		});

		// psi2 = 0
		psi2->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			const std::size_t n = x.extent(1);
			std::vector<T> values(n, T(0));
			return {values, {n}};
		});

		// phi3 = (1, 0) on the body-boundary adjoint forcing
		phi3->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			const std::size_t n = x.extent(1);
			std::vector<T> values(2 * n, T(0));

			for (std::size_t p = 0; p < n; ++p) {
				values[p] = 1.0;
				values[n + p] = 0.0;
			}

			return {values, {2, n}};
		});

		auto drag_dir = std::make_shared<fem::Function<T>>(V);

		drag_dir->interpolate([](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>> {
			const std::size_t n = x.extent(1);
			std::vector<T> values(2 * n, T(0));

			for (std::size_t p = 0; p < n; ++p) {
				values[p] = 1.0;
				values[n + p] = 0.0;
			}

			return {values, {2, n}};
		});

		// -------------------------------------------------------------------------
		// Forms
		// -------------------------------------------------------------------------
		fem::Form<T> a =
			fem::create_form<T>(*form_stokes_a, {W, W}, {{"ib", ib}, {"wb", wb}, {"bb", bb}}, {{"C", C}}, {}, {});

		fem::Form<T> L_form =
			fem::create_form<T>(*form_stokes_L, {W}, {{"f", f}, {"uin", uin}, {"ib", ib}}, {{"C", C}}, {}, {});

		fem::Form<T> a_adj =
			fem::create_form<T>(*form_stokes_a_adj, {Wa, Wa}, {{"ib", ib}, {"wb", wb}, {"bb", bb}}, {{"C", C}}, {}, {});

		fem::Form<T> L_adj = fem::create_form<T>(
			*form_stokes_L_adj, {Wa}, {{"psi1", psi1}, {"psi2", psi2}, {"phi3", phi3}, {"bb", bb}}, {{"C", C}}, {}, {});

		// -------------------------------------------------------------------------
		// Assemble linear system
		// -------------------------------------------------------------------------
		fem::Function<T> wh(W);
		// solve_linear_system(a, L_form, wh);

		auto t_primal_start = Clock::now();

		solve_linear_system_checked(a, L_form, wh, "primal");

		auto t_primal_end = Clock::now();

		const double primal_solve_time_ms =
    		std::chrono::duration<double, std::milli>(
        		t_primal_end - t_primal_start
    		).count();

		std::cout << "Primal solve time = "
          		<< primal_solve_time_ms
          		<< " ms\n";

		auto uh = wh.sub(0).collapse();
		auto ph = wh.sub(1).collapse();

		uh.x()->scatter_fwd();
		ph.x()->scatter_fwd();

		// auto uh_ptr = std::make_shared<fem::Function<T>>(std::move(uh));
		// auto ph_ptr = std::make_shared<fem::Function<T>>(std::move(ph));

		// uh_ptr->x()->scatter_fwd();
		// ph_ptr->x()->scatter_fwd();

		// fem::Form<T> J_drag_form = fem::create_form<T>(*form_stokes_J_drag_local, {Rspace},
		// 											   {
		// 												   {"u_drag", uh_ptr},
		// 												   {"p_drag", ph_ptr},
		// 												   {"drag_dir", drag_dir},
		// 												   {"bb", bb},
		// 											   },
		// 											   {}, {}, {});

		// const T J_value = fem::assemble_scalar(J_drag_form);
		// const double J_h = std::real(J_value);

		// std::cout << "Drag J_h = " << J_h << "\n";

		auto uh_ptr = std::make_shared<fem::Function<T>>(std::move(uh));
		auto ph_ptr = std::make_shared<fem::Function<T>>(std::move(ph));

		uh_ptr->x()->scatter_fwd();
		ph_ptr->x()->scatter_fwd();

		// -------------------------------------------------------------------------
		// Local DG0 drag contribution forms
		// -------------------------------------------------------------------------

		fem::Form<T> J_drag_viscous_local_form =
			fem::create_form<T>(
				*form_stokes_J_drag_viscous_local,
				{Rspace},
				{
					{"u_drag", uh_ptr},
					{"drag_dir", drag_dir},
					{"bb", bb},
				},
				{},
				{},
				{}
			);

		fem::Form<T> J_drag_pressure_local_form =
			fem::create_form<T>(
				*form_stokes_J_drag_pressure_local,
				{Rspace},
				{
					{"p_drag", ph_ptr},
					{"drag_dir", drag_dir},
					{"bb", bb},
				},
				{},
				{},
				{}
			);

		fem::Form<T> J_drag_total_local_form =
			fem::create_form<T>(
				*form_stokes_J_drag_total_local,
				{Rspace},
				{
					{"u_drag", uh_ptr},
					{"p_drag", ph_ptr},
					{"drag_dir", drag_dir},
					{"bb", bb},
				},
				{},
				{},
				{}
			);

		// -------------------------------------------------------------------------
		// Assemble local DG0 vectors
		// -------------------------------------------------------------------------

		la::Vector<T> J_viscous_local(
			Rspace->dofmap()->index_map,
			Rspace->dofmap()->index_map_bs()
		);

		la::Vector<T> J_pressure_local(
			Rspace->dofmap()->index_map,
			Rspace->dofmap()->index_map_bs()
		);

		la::Vector<T> J_total_local(
			Rspace->dofmap()->index_map,
			Rspace->dofmap()->index_map_bs()
		);

		std::ranges::fill(J_viscous_local.array(), T(0));
		std::ranges::fill(J_pressure_local.array(), T(0));
		std::ranges::fill(J_total_local.array(), T(0));

		fem::assemble_vector(J_viscous_local.array(), J_drag_viscous_local_form);
		fem::assemble_vector(J_pressure_local.array(), J_drag_pressure_local_form);
		fem::assemble_vector(J_total_local.array(), J_drag_total_local_form);

		J_viscous_local.scatter_rev(std::plus<T>());
		J_pressure_local.scatter_rev(std::plus<T>());
		J_total_local.scatter_rev(std::plus<T>());

		// -------------------------------------------------------------------------
		// Sum local contributions to get global scalar drag values
		// -------------------------------------------------------------------------

		double J_viscous = 0.0;
		double J_pressure = 0.0;
		double J_h = 0.0;

		for (const auto value : J_viscous_local.array())
			J_viscous += std::real(value);

		for (const auto value : J_pressure_local.array())
			J_pressure += std::real(value);

		for (const auto value : J_total_local.array())
			J_h += std::real(value);

		// If running in MPI, reduce sums across ranks
		double J_viscous_global = 0.0;
		double J_pressure_global = 0.0;
		double J_h_global = 0.0;

		MPI_Allreduce(&J_viscous, &J_viscous_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(&J_pressure, &J_pressure_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(&J_h, &J_h_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

		const double denom =
			std::abs(J_viscous_global) + std::abs(J_pressure_global);

		double viscous_fraction = 0.0;
		double pressure_fraction = 0.0;

		if (denom > 0.0)
		{
			viscous_fraction = std::abs(J_viscous_global) / denom;
			pressure_fraction = std::abs(J_pressure_global) / denom;
		}

		if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
		{
			std::cout << "Drag viscous contribution  = " << J_viscous_global << "\n";
			std::cout << "Drag pressure contribution = " << J_pressure_global << "\n";
			std::cout << "Drag J_h total             = " << J_h_global << "\n";
			std::cout << "Drag viscous fraction      = " << viscous_fraction << "\n";
			std::cout << "Drag pressure fraction     = " << pressure_fraction << "\n";
		}

		fem::Function<T> wah(Wa);
		// solve_linear_system(a_adj, L_adj, wah);

		auto t_adjoint_start = Clock::now();

		solve_linear_system_checked(a_adj, L_adj, wah, "adjoint");

		auto t_adjoint_end = Clock::now();

		const double adjoint_solve_time_ms =
    		std::chrono::duration<double, std::milli>(
        		t_adjoint_end - t_adjoint_start
    		).count();

		std::cout << "Adjoint solve time = "
          		<< adjoint_solve_time_ms
          		<< " ms\n";

		// Raw adjoint solution in adjoint spaces:
		//   phi_raw   in Va = P3 vector
		//   theta_raw in Qa = P2 scalar
		auto phi_raw = std::make_shared<fem::Function<T>>(wah.sub(0).collapse());
		auto theta_raw = std::make_shared<fem::Function<T>>(wah.sub(1).collapse());

		phi_raw->x()->scatter_fwd();
		theta_raw->x()->scatter_fwd();

		// -------------------------------------------------------------------------
		// L2 projection:
		//   phi_raw   -> V = P2 vector
		//   theta_raw -> Q = P1 scalar
		//
		// This matches:
		//   phi_fcn   = project(phi, V)
		//   theta_fcn = project(theta, Q)
		// -------------------------------------------------------------------------

		fem::Form<T> a_phi_proj = fem::create_form<T>(*form_stokes_a_phi_proj, {V, V}, {}, {}, {}, {});

		fem::Form<T> L_phi_proj = fem::create_form<T>(*form_stokes_L_phi_proj, {V}, {{"phi_src", phi_raw}}, {}, {}, {});

		fem::Form<T> a_theta_proj = fem::create_form<T>(*form_stokes_a_theta_proj, {Q, Q}, {}, {}, {}, {});

		fem::Form<T> L_theta_proj =
			fem::create_form<T>(*form_stokes_L_theta_proj, {Q}, {{"theta_src", theta_raw}}, {}, {}, {});

		fem::Function<T> phi_fcn(V);
		fem::Function<T> theta_fcn(Q);

		solve_linear_system(a_phi_proj, L_phi_proj, phi_fcn);
		solve_linear_system(a_theta_proj, L_theta_proj, theta_fcn);

		phi_fcn.x()->scatter_fwd();
		theta_fcn.x()->scatter_fwd();

		print_function_range(*uh_ptr, "u");
		print_function_range(*ph_ptr, "p");
		print_function_range(*phi_raw, "phi_raw");
		print_function_range(*theta_raw, "theta_raw");
		print_function_range(phi_fcn, "phi projected");
		print_function_range(theta_fcn, "theta projected");

		// -------------------------------------------------------------------------
		// Project phi_raw[0] into scalar CG3:
		//
		// Python equivalent:
		//   PhiComp = FunctionSpace(mesh, "CG", 3)
		//   phi_x_fcn = project(phi[0], PhiComp)
		// -------------------------------------------------------------------------

		fem::Form<T> a_phi_x_proj = fem::create_form<T>(*form_stokes_a_phi_x_proj, {PhiComp, PhiComp}, {}, {}, {}, {});

		fem::Form<T> L_phi_x_proj =
			fem::create_form<T>(*form_stokes_L_phi_x_proj, {PhiComp}, {{"phi_for_x", phi_raw}}, {}, {}, {});

		auto phi_x_fcn = std::make_shared<fem::Function<T>>(PhiComp);
		phi_x_fcn->name = "phi_x";

		solve_linear_system_checked(a_phi_x_proj, L_phi_x_proj, *phi_x_fcn, "project phi_x");
		phi_x_fcn->x()->scatter_fwd();

		// -------------------------------------------------------------------------
		// Project Hessian grad(grad(phi_x_fcn)) into DG0 tensor space:
		//
		// Python equivalent:
		//   Tspace = TensorFunctionSpace(mesh, "DG", 0)
		//   H_phi_x = project(grad(grad(phi_x_fcn)), Tspace)
		// -------------------------------------------------------------------------

		fem::Form<T> a_H_phi_x = fem::create_form<T>(*form_stokes_a_H_phi_x, {Tspace, Tspace}, {}, {}, {}, {});

		fem::Form<T> L_H_phi_x =
			fem::create_form<T>(*form_stokes_L_H_phi_x, {Tspace}, {{"phi_x_src", phi_x_fcn}}, {}, {}, {});

		auto H_phi_x = std::make_shared<fem::Function<T>>(Tspace);
		H_phi_x->name = "H_phi_x";

		solve_linear_system_checked(a_H_phi_x, L_H_phi_x, *H_phi_x, "project Hessian phi_x");
		H_phi_x->x()->scatter_fwd();

		print_vector_diagnostics<T>(H_phi_x->x()->array(), "H_phi_x raw dofs");

		// -------------------------------------------------------------------------
		// Cellwise metric from DG0 tensor Hessian
		// -------------------------------------------------------------------------

		//   auto topology = mesh->topology();
		//   const int tdim = topology->dim();

		//   const auto cell_map = topology->index_map(tdim);
		//   const std::int32_t num_owned_cells = cell_map->size_local();

		//   std::vector<CellMetric> cell_metric(num_owned_cells);

		//   const auto Hdofs = Tspace->dofmap();
		//   const int Hbs = Hdofs->bs();

		//   const auto& Hvals = H_phi_x->x()->array();

		//   for (std::int32_t cell = 0; cell < num_owned_cells; ++cell)
		//   {
		//       const auto dofs = Hdofs->cell_dofs(cell);

		//       std::array<double, 4> Hloc = {0.0, 0.0, 0.0, 0.0};

		//       if (Hbs == 4 && dofs.size() == 1)
		//       {
		//           // Blocked tensor DG0 layout:
		//           // one block dof per cell, block size 4.
		//           const std::int32_t d = dofs[0];

		//           Hloc[0] = std::real(Hvals[Hbs * d + 0]);
		//           Hloc[1] = std::real(Hvals[Hbs * d + 1]);
		//           Hloc[2] = std::real(Hvals[Hbs * d + 2]);
		//           Hloc[3] = std::real(Hvals[Hbs * d + 3]);
		//       }
		//       else if (Hbs == 1 && dofs.size() >= 4)
		//       {
		//           // Unblocked fallback layout.
		//           Hloc[0] = std::real(Hvals[dofs[0]]);
		//           Hloc[1] = std::real(Hvals[dofs[1]]);
		//           Hloc[2] = std::real(Hvals[dofs[2]]);
		//           Hloc[3] = std::real(Hvals[dofs[3]]);
		//       }
		//       else
		//       {
		//           throw std::runtime_error(
		//               "Unexpected DG0 tensor dof layout for H_phi_x");
		//       }

		//       // DG0 tensor in 2D has components:
		//       //
		//       // [H11, H12,
		//       //  H21, H22]
		//       //
		//       // Same interpretation as your Python:
		//       //
		//       // Hmat = [[Hloc[0], Hloc[1]],
		//       //         [Hloc[2], Hloc[3]]]
		//       cell_metric[cell] = compute_metric_from_hessian(
		//           Hloc[0],
		//           Hloc[1],
		//           Hloc[2],
		//           Hloc[3]);
		//   }

		//   fem::Function<T> curvature(Rspace);
		//   fem::Function<T> anis(Rspace);
		//   fem::Function<T> strong_dir(Dspace);

		//   curvature.name = "abs_lambda1";
		//   anis.name = "anis_ratio";
		//   strong_dir.name = "strong_hessian_direction";

		//   auto curv_vals = curvature.x()->array();
		//   auto anis_vals = anis.x()->array();
		//   auto dir_vals = strong_dir.x()->array();

		//   const auto Rdofs = Rspace->dofmap();
		//   const int Rbs = Rdofs->bs();

		//   const auto Ddofs = Dspace->dofmap();
		//   const int Dbs = Ddofs->bs();

		//   for (std::int32_t cell = 0; cell < num_owned_cells; ++cell)
		//   {
		//       const CellMetric& m = cell_metric[cell];

		//       {
		//           const auto dofs = Rdofs->cell_dofs(cell);
		//           const std::int32_t d = dofs[0];

		//           curv_vals[Rbs * d] = std::abs(m.lambda1);
		//           anis_vals[Rbs * d] = m.anis_ratio;
		//       }

		//       {
		//           const auto dofs = Ddofs->cell_dofs(cell);
		//           const std::int32_t d = dofs[0];

		//           if (Dbs == 2)
		//           {
		//               // Same as your Python quiver:
		//               //
		//               // U.append(abs(lam1) * e1[0])
		//               // V.append(abs(lam1) * e1[1])
		//               dir_vals[Dbs * d + 0] = std::abs(m.lambda1) * m.dir_strong[0];
		//               dir_vals[Dbs * d + 1] = std::abs(m.lambda1) * m.dir_strong[1];
		//           }
		//           else
		//           {
		//               throw std::runtime_error(
		//                   "Unexpected DG0 vector dof layout for strong_dir");
		//           }
		//       }
		//   }

		//   curvature.x()->scatter_fwd();
		//   anis.x()->scatter_fwd();
		//   strong_dir.x()->scatter_fwd();

		// -------------------------------------------------------------------------
		// Cellwise metric from DG0 tensor Hessian
		// -------------------------------------------------------------------------

		auto topology = mesh->topology();
		const int tdim = topology->dim();

		const auto cell_map = topology->index_map(tdim);
		const std::int32_t num_owned_cells = cell_map->size_local();

		const auto Hdofs = Tspace->dofmap();
		const int Hbs = Hdofs->bs();

		const auto Rdofs = Rspace->dofmap();
		const int Rbs = Rdofs->bs();

		const auto Ddofs = Dspace->dofmap();
		const int Dbs = Ddofs->bs();

		if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0) {
			std::cout << "num_owned_cells = " << num_owned_cells << "\n";
			std::cout << "Hbs = " << Hbs << "\n";
			std::cout << "Rbs = " << Rbs << "\n";
			std::cout << "Dbs = " << Dbs << "\n";
		}

		const auto &Hvals = H_phi_x->x()->array();

		// Store one Hessian-based metric per owned cell.
		// You can use this later for directional refinement or Gmsh metric export.
		std::vector<CellMetric> cell_metric(num_owned_cells);

		fem::Function<T> curvature(Rspace);
		fem::Function<T> anis(Rspace);
		fem::Function<T> strong_dir(Dspace);

		curvature.name = "abs_lambda1";
		anis.name = "anis_ratio";
		strong_dir.name = "strong_hessian_direction";

		std::span<T> curv_vals = curvature.x()->array();
		std::span<T> anis_vals = anis.x()->array();
		std::span<T> dir_vals = strong_dir.x()->array();

		for (std::int32_t cell = 0; cell < num_owned_cells; ++cell) {
			const auto hdofs = Hdofs->cell_dofs(cell);

			std::array<double, 4> Hloc = {0.0, 0.0, 0.0, 0.0};

			if (Hbs == 4 && hdofs.size() == 1) {
				const std::int32_t d = hdofs[0];

				Hloc[0] = std::real(Hvals[4 * d + 0]);
				Hloc[1] = std::real(Hvals[4 * d + 1]);
				Hloc[2] = std::real(Hvals[4 * d + 2]);
				Hloc[3] = std::real(Hvals[4 * d + 3]);
			} else if (Hbs == 1 && hdofs.size() >= 4) {
				Hloc[0] = std::real(Hvals[hdofs[0]]);
				Hloc[1] = std::real(Hvals[hdofs[1]]);
				Hloc[2] = std::real(Hvals[hdofs[2]]);
				Hloc[3] = std::real(Hvals[hdofs[3]]);
			} else {
				throw std::runtime_error("Unexpected DG0 tensor dof layout for H_phi_x");
			}

			// Python equivalent:
			//
			// Hmat = [[Hloc[0], Hloc[1]],
			//         [Hloc[2], Hloc[3]]]
			//
			// Hmat = 0.5 * (Hmat + Hmat.T)
			const double Hxx = Hloc[0];
			const double Hxy = 0.5 * (Hloc[1] + Hloc[2]);
			const double Hyy = Hloc[3];

			// Eigenvalues of symmetric 2x2 matrix:
			//
			// [Hxx Hxy]
			// [Hxy Hyy]
			const double tr_half = 0.5 * (Hxx + Hyy);
			const double diff_half = 0.5 * (Hxx - Hyy);
			const double rad = std::sqrt(diff_half * diff_half + Hxy * Hxy);

			double lam_a = tr_half + rad;
			double lam_b = tr_half - rad;

			auto eigenvector = [](double a, double b, double d, double lambda) {
				std::array<double, 2> e = {b, lambda - a};

				double n = std::sqrt(e[0] * e[0] + e[1] * e[1]);

				if (n > 1.0e-14) {
					e[0] /= n;
					e[1] /= n;
					return e;
				}

				// Fallback for almost diagonal matrices
				if (std::abs(a - lambda) <= std::abs(d - lambda))
					return std::array<double, 2>{1.0, 0.0};

				return std::array<double, 2>{0.0, 1.0};
			};

			std::array<double, 2> e_a = eigenvector(Hxx, Hxy, Hyy, lam_a);
			std::array<double, 2> e_b = eigenvector(Hxx, Hxy, Hyy, lam_b);

			double lambda1;
			double lambda2;
			std::array<double, 2> e1;
			std::array<double, 2> e2;

			// // Sort by absolute curvature magnitude, descending
			// if (std::abs(lam_a) >= std::abs(lam_b))
			// {
			//     lambda1 = lam_a;
			//     lambda2 = lam_b;
			//     e1 = e_a;
			//     e2 = e_b;
			// }
			// else
			// {
			//     lambda1 = lam_b;
			//     lambda2 = lam_a;
			//     e1 = e_b;
			//     e2 = e_a;
			// }

			// const double anis_ratio = std::sqrt(
			//     (std::abs(lambda1) + 1.0e-12)
			//     / (std::abs(lambda2) + 1.0e-12));

			CellMetric m;

			// Sort by absolute curvature magnitude, descending.
			if (std::abs(lam_a) >= std::abs(lam_b)) {
				m.lambda1 = lam_a;
				m.lambda2 = lam_b;
				m.dir_strong = e_a;
				m.dir_weak = e_b;
			} else {
				m.lambda1 = lam_b;
				m.lambda2 = lam_a;
				m.dir_strong = e_b;
				m.dir_weak = e_a;
			}

			m.anis_ratio = std::sqrt((std::abs(m.lambda1) + 1.0e-12) / (std::abs(m.lambda2) + 1.0e-12));

			cell_metric[cell] = m;

			// Debug first few cells
			if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0 && cell < 10) {
				std::cout << "cell " << cell << " H=[" << Hloc[0] << ", " << Hloc[1] << "; " << Hloc[2] << ", "
						  << Hloc[3] << "]" << " sym=[" << Hxx << ", " << Hxy << "; " << Hxy << ", " << Hyy << "]"
						  << " lambda1=" << m.lambda1 << " lambda2=" << m.lambda2 << " anis=" << m.anis_ratio << " e1=("
						  << m.dir_strong[0] << ", " << m.dir_strong[1] << ")" << "\n";
			}

			// Write abs(lambda1) and anis_ratio to scalar DG0 spaces
			{
				const auto rdofs = Rdofs->cell_dofs(cell);

				if (Rbs == 1 && rdofs.size() >= 1) {
					const std::int32_t d = rdofs[0];

					curv_vals[d] = std::abs(m.lambda1);
					anis_vals[d] = m.anis_ratio;
				} else {
					throw std::runtime_error("Unexpected DG0 scalar dof layout");
				}
			}

			// Write abs(lambda1) * strongest eigenvector to vector DG0 space
			{
				const auto ddofs = Ddofs->cell_dofs(cell);

				if (Dbs == 2 && ddofs.size() >= 1) {
					const std::int32_t d = ddofs[0];

					dir_vals[2 * d + 0] = std::abs(m.lambda1) * m.dir_strong[0];
					dir_vals[2 * d + 1] = std::abs(m.lambda1) * m.dir_strong[1];
				} else if (Dbs == 1 && ddofs.size() >= 2) {
					dir_vals[ddofs[0]] = std::abs(m.lambda1) * m.dir_strong[0];
					dir_vals[ddofs[1]] = std::abs(m.lambda1) * m.dir_strong[1];
				} else {
					throw std::runtime_error("Unexpected DG0 vector dof layout");
				}
			}
		}

		curvature.x()->scatter_fwd();
		anis.x()->scatter_fwd();
		strong_dir.x()->scatter_fwd();

		print_vector_diagnostics<T>(curvature.x()->array(), "curvature abs_lambda1 dofs");
		print_vector_diagnostics<T>(anis.x()->array(), "anis_ratio dofs");
		print_vector_diagnostics<T>(strong_dir.x()->array(), "strong_dir dofs");

		// const double h_min = 0.04;
		// const double h_max = 0.30;
		// const double scale = 0.5;
		// const double max_anisotropy = 10.0;
		const double h_min = 0.025;
		const double h_max = 0.25;
		const double scale = 0.30;
		const double max_anisotropy = 15.0;

		//   std::vector<MetricTensor2D> metrics(num_owned_cells);

		//     const double h = 0.15;
		//     const double mu = 1.0 / (h * h);

		//     for (std::int32_t cell = 0; cell < num_owned_cells; ++cell)
		//     {
		//     metrics[cell].m11 = mu;
		//     metrics[cell].m12 = 0.0;
		//     metrics[cell].m22 = mu;
		//     }

		//     write_gmsh_metric_pos<U>(
		//         mesh,
		//         std::span<const MetricTensor2D>(metrics.data(), metrics.size()),
		//         "metric.pos");

		std::vector<MetricTensor2D> metrics(num_owned_cells);

		for (std::int32_t cell = 0; cell < num_owned_cells; ++cell) {
			metrics[cell] = metric_from_hessian_metric(cell_metric[cell], h_min, h_max, scale, max_anisotropy);
		}

		print_metric_tensor_diagnostics(std::span<const MetricTensor2D>(metrics.data(), metrics.size()));

		std::filesystem::path mesh_path(mesh_filename);

		const std::filesystem::path metric_filename =
    		mesh_path.parent_path()
    		/ (mesh_path.stem().string() + "_metric.pos");

		std::cout << "Metric file = " << metric_filename.string() << "\n";

		write_gmsh_metric_pos<U>(mesh, std::span<const MetricTensor2D>(metrics.data(), metrics.size()),
								 metric_filename.string());

		// -------------------------------------------------------------------------
		// Write output
		// -------------------------------------------------------------------------
		std::filesystem::create_directories(output_dir);

		io::VTKFile ufile(MPI_COMM_WORLD, output_dir + "/u.pvd", "w");
		ufile.write<T>({std::cref(*uh_ptr)}, 0.0);

		io::VTKFile pfile(MPI_COMM_WORLD, output_dir + "/p.pvd", "w");
		pfile.write<T>({std::cref(*ph_ptr)}, 0.0);

		io::VTKFile phifile(MPI_COMM_WORLD, output_dir + "/phi.pvd", "w");
		phifile.write<T>({std::cref(phi_fcn)}, 0.0);

		io::VTKFile thetafile(MPI_COMM_WORLD, output_dir + "/theta.pvd", "w");
		thetafile.write<T>({std::cref(theta_fcn)}, 0.0);

		io::VTKFile phixfile(MPI_COMM_WORLD, output_dir + "phi_x.pvd", "w");
		phixfile.write<T>({std::cref(*phi_x_fcn)}, 0.0);

		io::VTKFile hfile(MPI_COMM_WORLD, output_dir + "/H_phi_x.pvd", "w");
		hfile.write<T>({std::cref(*H_phi_x)}, 0.0);

		io::VTKFile curvfile(MPI_COMM_WORLD, output_dir + "/curvature.pvd", "w");
		curvfile.write<T>({std::cref(curvature)}, 0.0);

		io::VTKFile anisfile(MPI_COMM_WORLD, output_dir + "/anis_ratio.pvd", "w");
		anisfile.write<T>({std::cref(anis)}, 0.0);

		io::VTKFile dirfile(MPI_COMM_WORLD, output_dir + "/strong_hessian_direction.pvd", "w");
		dirfile.write<T>({std::cref(strong_dir)}, 0.0);

		if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0) {
			std::cout << "Wrote primal solution: " << output_dir << "/u.pvd, p.pvd\n";
			std::cout << "Wrote adjoint solution: " << output_dir << "/phi.pvd, theta.pvd\n";
		}
	}

	PetscFinalize();
	return 0;
}
