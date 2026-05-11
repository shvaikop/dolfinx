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
#include <numeric>
#include <memory>
#include <petscksp.h>
#include <petscmat.h>
#include <petscsys.h>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace dolfinx;

using T = PetscScalar;
using U = typename dolfinx::scalar_value_t<T>;

template <std::floating_point X>
std::shared_ptr<dolfinx::mesh::Mesh<X>> refine_around_circle(
    std::shared_ptr<dolfinx::mesh::Mesh<X>> msh,
    double xc,
    double yc,
    double radius,
    int levels)
{
  namespace dm = dolfinx::mesh;
  namespace dr = dolfinx::refinement;

  for (int level = 0; level < levels; ++level)
  {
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

    for (std::size_t i = 0; i < cells.size(); ++i)
    {
      const double x = midpoints[3 * i + 0];
      const double y = midpoints[3 * i + 1];

      const double dx = x - xc;
      const double dy = y - yc;

      if (dx * dx + dy * dy < r2)
        marked_cells.push_back(cells[i]);
    }

    if (marked_cells.empty())
    {
      if (dolfinx::MPI::rank(msh->comm()) == 0)
      {
        std::cout << "No cells marked for refinement at level "
                  << level << "\n";
      }
      continue;
    }

    // DOLFINx refinement takes edges, so collect edges incident to marked cells.
    std::vector<std::int32_t> marked_edges = dm::compute_incident_entities(
        *topology, marked_cells, tdim, 1);

    std::ranges::sort(marked_edges);
    auto [unique_begin, unique_end] = std::ranges::unique(marked_edges);
    marked_edges.erase(unique_begin, unique_end);

    if (dolfinx::MPI::rank(msh->comm()) == 0)
    {
      std::cout << "Refinement level " << level
                << ": marked " << marked_cells.size()
                << " owned cells and " << marked_edges.size()
                << " edges\n";
    }

    std::optional<std::span<const std::int32_t>> edge_span
        = std::span<const std::int32_t>(marked_edges.data(),
                                        marked_edges.size());

    auto [refined_mesh, parent_cell, parent_facet] = dr::refine(
        *msh,
        edge_span,
        dr::IdentityPartitionerPlaceholder(),
        dr::Option::parent_cell);

    msh = std::make_shared<dm::Mesh<X>>(std::move(refined_mesh));
  }

  return msh;
}

void solve_linear_system_checked(
    const fem::Form<T>& a,
    const fem::Form<T>& L,
    fem::Function<T>& x,
    const std::string& label
    ) {
  la::petsc::Matrix A(fem::petsc::create_matrix(a), false);

  la::Vector<T> b(
      L.function_spaces()[0]->dofmap()->index_map,
      L.function_spaces()[0]->dofmap()->index_map_bs());

  MatZeroEntries(A.mat());

  fem::assemble_matrix(
      la::petsc::Matrix::set_block_fn(A.mat(), ADD_VALUES),
      a,
      {});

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

  if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
  {
    std::cout << "[" << label << "] RHS norm = " << bnorm << "\n";

    if (missing_diag)
    {
      std::cout << "[" << label
                << "] WARNING: missing diagonal at row "
                << missing_row << "\n";
    }
  }

  KSP ksp;
  KSPCreate(MPI_COMM_WORLD, &ksp);
  KSPSetOperators(ksp, A.mat(), A.mat());

  KSPSetType(ksp, KSPPREONLY);

  PC pc;
  KSPGetPC(ksp, &pc);
  PCSetType(pc, PCLU);

  KSPSetFromOptions(ksp);

  KSPSolve(ksp, _b.vec(), _x.vec());

  KSPConvergedReason reason;
  KSPGetConvergedReason(ksp, &reason);

  PetscReal rnorm = 0.0;
  KSPGetResidualNorm(ksp, &rnorm);

  if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
  {
    std::cout << "[" << label << "] KSP reason = "
              << static_cast<int>(reason)
              << ", residual norm = " << rnorm << "\n";
  }

  if (reason < 0)
  {
    KSPDestroy(&ksp);
    throw std::runtime_error(
        "PETSc solve failed for system '" + label + "'");
  }

  KSPDestroy(&ksp);

  x.x()->scatter_fwd();
}


void solve_linear_system(const fem::Form<T>& a,
                         const fem::Form<T>& L,
                         fem::Function<T>& x)
{
    la::petsc::Matrix A(fem::petsc::create_matrix(a), false);

    la::Vector<T> b(
        L.function_spaces()[0]->dofmap()->index_map,
        L.function_spaces()[0]->dofmap()->index_map_bs());

    MatZeroEntries(A.mat());

    fem::assemble_matrix(
        la::petsc::Matrix::set_block_fn(A.mat(), ADD_VALUES),
        a,
        {});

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

template <typename T>
void print_function_range(const dolfinx::fem::Function<T>& f,
                          const std::string& name)
{
    const auto& values = f.x()->array();

    double local_min = std::numeric_limits<double>::infinity();
    double local_max = -std::numeric_limits<double>::infinity();

    for (const auto& z : values)
    {
        const double v = std::real(z);
        local_min = std::min(local_min, v);
        local_max = std::max(local_max, v);
    }

    double global_min = 0.0;
    double global_max = 0.0;

    MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
    {
        std::cout << name << " range: ["
                  << global_min << ", " << global_max << "]\n";
    }
}


int main(int argc, char* argv[])
{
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
    const std::string mesh_filename
        = argc > 1 ? std::string(argv[1]) : "stokes_drag_mesh.xdmf";

    const std::string grid_name
        = argc > 2 ? std::string(argv[2]) : "Grid";

    // -------------------------------------------------------------------------
    // Read XDMF mesh generated by your gmsh + meshio script
    // -------------------------------------------------------------------------
    io::XDMFFile xdmf(MPI_COMM_WORLD, mesh_filename, "r");

    auto [cell_type, cell_degree] = xdmf.read_cell_type(grid_name);

    auto cmap = fem::CoordinateElement<U>(
        cell_type, cell_degree, basix::element::lagrange_variant::unset);

    auto mesh = std::make_shared<mesh::Mesh<U>>(
        xdmf.read_mesh(cmap, mesh::GhostMode::shared_facet, grid_name));

      // Refine around the circular obstacle from your mesh script:
      // center = (1.0, 2.0), radius of refinement region = 1.0.
      mesh = refine_around_circle<U>(
          mesh,
          1.0,  // circle center x
          2.0,  // circle center y
          1.0,  // refinement radius
          1     // number of refinement levels
      );

    // Boundary integration over ds needs facet-to-cell connectivity.
    mesh->topology_mutable()->create_connectivity(1, 2);
    mesh->topology_mutable()->create_connectivity(2, 1);

    // -------------------------------------------------------------------------
    // Function spaces
    // -------------------------------------------------------------------------
      auto P1 = basix::create_element<U>(
        basix::element::family::P,
        basix::cell::type::triangle,
        1,
        basix::element::lagrange_variant::unset,
        basix::element::dpc_variant::unset,
        false);

      auto P2 = basix::create_element<U>(
          basix::element::family::P,
          basix::cell::type::triangle,
          2,
          basix::element::lagrange_variant::unset,
          basix::element::dpc_variant::unset,
          false);

      auto P3 = basix::create_element<U>(
        basix::element::family::P,
        basix::cell::type::triangle,
        3,
        basix::element::lagrange_variant::equispaced,
        basix::element::dpc_variant::unset,
        false);

      // Primal spaces: P2 velocity, P1 pressure
      auto V_el = std::make_shared<fem::FiniteElement<U>>(
          P2, std::vector<std::size_t>{2});

      auto Q_el = std::make_shared<fem::FiniteElement<U>>(P1);

      std::vector<std::shared_ptr<const fem::FiniteElement<U>>> primal_sub_elements
          = {V_el, Q_el};

      auto W_el = std::make_shared<fem::FiniteElement<U>>(primal_sub_elements);

      auto V = std::make_shared<fem::FunctionSpace<U>>(
          fem::create_functionspace<U>(mesh, V_el));

      auto Q = std::make_shared<fem::FunctionSpace<U>>(
          fem::create_functionspace<U>(mesh, Q_el));

      auto W = std::make_shared<fem::FunctionSpace<U>>(
          fem::create_functionspace<U>(mesh, W_el));

      // Adjoint spaces: P3 velocity, P2 pressure
      auto Va_el = std::make_shared<fem::FiniteElement<U>>(
          P3, std::vector<std::size_t>{2});

      auto Qa_el = std::make_shared<fem::FiniteElement<U>>(P2);

      std::vector<std::shared_ptr<const fem::FiniteElement<U>>> adjoint_sub_elements
          = {Va_el, Qa_el};

      auto Wa_el = std::make_shared<fem::FiniteElement<U>>(adjoint_sub_elements);

      auto Va = std::make_shared<fem::FunctionSpace<U>>(
          fem::create_functionspace<U>(mesh, Va_el));

      auto Qa = std::make_shared<fem::FunctionSpace<U>>(
          fem::create_functionspace<U>(mesh, Qa_el));

      auto Wa = std::make_shared<fem::FunctionSpace<U>>(
          fem::create_functionspace<U>(mesh, Wa_el));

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
    f->interpolate(
        [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
        {
          const std::size_t n = x.extent(1);
          std::vector<T> values(2 * n, T(0));
          return {values, {2, n}};
        });

    // Parabolic inflow for H = 4:
    //
    // uin_x = 4 * y * (H - y) / H^2
    // uin_y = 0
    uin->interpolate(
        [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
        {
          constexpr double H = 4.0;

          const std::size_t n = x.extent(1);
          std::vector<T> values(2 * n, T(0));

          for (std::size_t p = 0; p < n; ++p)
          {
            const auto y = x(1, p);
            values[p] = 4.0 * y * (H - y) / (H * H);
            values[n + p] = 0.0;
          }

          return {values, {2, n}};
        });

    // ib = 1 on inflow x = 0, otherwise 0
ib->interpolate(
    [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
    {
      constexpr double XMIN = 0.0;
      constexpr double eps = 1.0e-10;

      const std::size_t n = x.extent(1);
      std::vector<T> values(n, T(0));

      for (std::size_t p = 0; p < n; ++p)
      {
        const double x0 = x(0, p);
        values[p] = std::abs(x0 - XMIN) < eps ? T(1) : T(0);
      }

      return {values, {n}};
    });


// wb = 1 only on top and bottom walls, y = 0 or y = H.
// Important: this should NOT include the obstacle boundary.
wb->interpolate(
    [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
    {
      constexpr double YMIN = 0.0;
      constexpr double YMAX = 4.0;
      constexpr double eps = 1.0e-10;

      const std::size_t n = x.extent(1);
      std::vector<T> values(n, T(0));

      for (std::size_t p = 0; p < n; ++p)
      {
        const double y = x(1, p);

        values[p] =
            (std::abs(y - YMIN) < eps || std::abs(y - YMAX) < eps)
                ? T(1)
                : T(0);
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
bb->interpolate(
    [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
    {
      constexpr double XMIN = 0.0;
      constexpr double XMAX = 4.0;
      constexpr double YMIN = 0.0;
      constexpr double YMAX = 4.0;
      constexpr double eps = 1.0e-10;

      const std::size_t n = x.extent(1);
      std::vector<T> values(n, T(0));

      for (std::size_t p = 0; p < n; ++p)
      {
        const double x0 = x(0, p);
        const double y = x(1, p);

        values[p] =
            (x0 > XMIN + eps && x0 < XMAX - eps
             && y > YMIN + eps && y < YMAX - eps)
                ? T(1)
                : T(0);
      }

      return {values, {n}};
    });

      // psi1 = (0, 0)
      psi1->interpolate(
          [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
          {
            const std::size_t n = x.extent(1);
            std::vector<T> values(2 * n, T(0));
            return {values, {2, n}};
          });

      // psi2 = 0
      psi2->interpolate(
          [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
          {
            const std::size_t n = x.extent(1);
            std::vector<T> values(n, T(0));
            return {values, {n}};
          });

      // phi3 = (1, 0) on the body-boundary adjoint forcing
      phi3->interpolate(
          [](auto x) -> std::pair<std::vector<T>, std::vector<std::size_t>>
          {
            const std::size_t n = x.extent(1);
            std::vector<T> values(2 * n, T(0));

            for (std::size_t p = 0; p < n; ++p)
            {
              values[p] = 1.0;
              values[n + p] = 0.0;
            }

            return {values, {2, n}};
          });

    // -------------------------------------------------------------------------
    // Forms
    // -------------------------------------------------------------------------
      fem::Form<T> a = fem::create_form<T>(
      *form_stokes_a,
      {W, W},
      {{"ib", ib}, {"wb", wb}, {"bb", bb}},
      {{"C", C}},
      {},
      {});

      fem::Form<T> L_form = fem::create_form<T>(
          *form_stokes_L,
          {W},
          {{"f", f}, {"uin", uin}, {"ib", ib}},
          {{"C", C}},
          {},
          {});

      fem::Form<T> a_adj = fem::create_form<T>(
          *form_stokes_a_adj,
          {Wa, Wa},
          {{"ib", ib}, {"wb", wb}, {"bb", bb}},
          {{"C", C}},
          {},
          {});

      fem::Form<T> L_adj = fem::create_form<T>(
          *form_stokes_L_adj,
          {Wa},
          {{"psi1", psi1}, {"psi2", psi2}, {"phi3", phi3}, {"bb", bb}},
          {{"C", C}},
          {},
          {});

    // -------------------------------------------------------------------------
    // Assemble linear system
    // -------------------------------------------------------------------------
      fem::Function<T> wh(W);
      // solve_linear_system(a, L_form, wh);
      solve_linear_system_checked(a, L_form, wh, "primal");

      auto uh = wh.sub(0).collapse();
      auto ph = wh.sub(1).collapse();

      uh.x()->scatter_fwd();
      ph.x()->scatter_fwd();

      fem::Function<T> wah(Wa);
      // solve_linear_system(a_adj, L_adj, wah);
      solve_linear_system_checked(a_adj, L_adj, wah, "adjoint");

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

      fem::Form<T> a_phi_proj = fem::create_form<T>(
          *form_stokes_a_phi_proj,
          {V, V},
          {},
          {},
          {},
          {});

      fem::Form<T> L_phi_proj = fem::create_form<T>(
          *form_stokes_L_phi_proj,
          {V},
          {{"phi_src", phi_raw}},
          {},
          {},
          {});

      fem::Form<T> a_theta_proj = fem::create_form<T>(
          *form_stokes_a_theta_proj,
          {Q, Q},
          {},
          {},
          {},
          {});

      fem::Form<T> L_theta_proj = fem::create_form<T>(
          *form_stokes_L_theta_proj,
          {Q},
          {{"theta_src", theta_raw}},
          {},
          {},
          {});

      fem::Function<T> phi_fcn(V);
      fem::Function<T> theta_fcn(Q);

      solve_linear_system(a_phi_proj, L_phi_proj, phi_fcn);
      solve_linear_system(a_theta_proj, L_theta_proj, theta_fcn);

      phi_fcn.x()->scatter_fwd();
      theta_fcn.x()->scatter_fwd();

      print_function_range(uh, "u");
      print_function_range(ph, "p");
      print_function_range(*phi_raw, "phi_raw");
      print_function_range(*theta_raw, "theta_raw");
      print_function_range(phi_fcn, "phi projected");
      print_function_range(theta_fcn, "theta projected");

    // -------------------------------------------------------------------------
    // Write output
    // -------------------------------------------------------------------------
      std::filesystem::create_directories("results-Stokes");

      io::VTKFile ufile(MPI_COMM_WORLD, "results-Stokes/u.pvd", "w");
      ufile.write<T>({std::cref(uh)}, 0.0);

      io::VTKFile pfile(MPI_COMM_WORLD, "results-Stokes/p.pvd", "w");
      pfile.write<T>({std::cref(ph)}, 0.0);

      io::VTKFile phifile(MPI_COMM_WORLD, "results-Stokes/phi.pvd", "w");
      phifile.write<T>({std::cref(phi_fcn)}, 0.0);

      io::VTKFile thetafile(MPI_COMM_WORLD, "results-Stokes/theta.pvd", "w");
      thetafile.write<T>({std::cref(theta_fcn)}, 0.0);

      if (dolfinx::MPI::rank(MPI_COMM_WORLD) == 0)
      {
          std::cout << "Wrote primal solution: results-Stokes/u.pvd, p.pvd\n";
          std::cout << "Wrote adjoint solution: results-Stokes/phi.pvd, theta.pvd\n";
      }
  }

  PetscFinalize();
  return 0;
}
