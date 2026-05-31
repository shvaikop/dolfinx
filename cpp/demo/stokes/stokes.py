from basix import LagrangeVariant
from basix.ufl import element, mixed_element
from ufl import (
    CellDiameter,
    Coefficient,
    Constant,
    FunctionSpace,
    FacetNormal,
    Mesh,
    TestFunctions,
    TestFunction,
    TrialFunctions,
    TrialFunction,
    div,
    ds,
    dx,
    grad,
    inner,
)

# Geometry mesh: 2D triangle mesh with linear geometry
coord_element = element("Lagrange", "triangle", 1, shape=(2,))
mesh = Mesh(coord_element)

# -------------------------------------------------------------------------
# Primal Taylor-Hood spaces: P2 velocity, P1 pressure
# -------------------------------------------------------------------------
VE = element("Lagrange", "triangle", 2, shape=(2,))
QE = element("Lagrange", "triangle", 1)
WE = mixed_element([VE, QE])

W = FunctionSpace(mesh, WE)
V = FunctionSpace(mesh, VE)
Q = FunctionSpace(mesh, QE)

u, p = TrialFunctions(W)
v, q = TestFunctions(W)

# -------------------------------------------------------------------------
# Adjoint spaces: P3 adjoint velocity, P2 adjoint pressure
# -------------------------------------------------------------------------
VEa = element("Lagrange", "triangle", 3, shape=(2,), lagrange_variant=LagrangeVariant.equispaced)
QEa = element("Lagrange", "triangle", 2)
WEa = mixed_element([VEa, QEa])

Wa = FunctionSpace(mesh, WEa)
Va = FunctionSpace(mesh, VEa)
Qa = FunctionSpace(mesh, QEa)

phi, theta = TrialFunctions(Wa)
va, qa = TestFunctions(Wa)

# -------------------------------------------------------------------------
# Primal coefficients
# -------------------------------------------------------------------------
f = Coefficient(V)
uin = Coefficient(V)

# Boundary selector functions
ib = Coefficient(Q)  # inlet x = 0
wb = Coefficient(Q)  # top/bottom walls
bb = Coefficient(Q)  # obstacle/body boundary

# -------------------------------------------------------------------------
# Adjoint data
# -------------------------------------------------------------------------
psi1 = Coefficient(Va)   # vector volume functional weight
psi2 = Coefficient(Qa)   # scalar pressure functional weight
phi3 = Coefficient(Va)   # body-boundary adjoint data, e.g. (1, 0)

C = Constant(mesh)

h = CellDiameter(mesh)
gamma = C / h

# -------------------------------------------------------------------------
# Primal problem
# -------------------------------------------------------------------------
a = (
        -p * div(v) * dx
        + inner(grad(u), grad(v)) * dx
        + div(u) * q * dx
        + gamma
        * (
                ib * inner(u, v)
                + wb * inner(u, v)
                + bb * inner(u, v)
        )
        * ds
)

L = (
        inner(f, v) * dx
        + gamma * ib * inner(uin, v) * ds
)

# -------------------------------------------------------------------------
# Adjoint problem
# -------------------------------------------------------------------------

a_adj = (
        -qa * div(phi) * dx
        + inner(grad(va), grad(phi)) * dx
        + div(va) * theta * dx
        + gamma
        * (
                ib * inner(phi, va)
                + wb * inner(phi, va)
                + bb * inner(phi, va)
        )
        * ds
)

L_adj = (
        inner(va, psi1) * dx
        + qa * psi2 * dx
        + gamma * bb * inner(phi3, va) * ds
)


# -------------------------------------------------------------------------
# L2 projection of adjoint solution into primal output spaces
#
# Python legacy equivalent:
#   phi_fcn   = project(phi, V)
#   theta_fcn = project(theta, Q)
# -------------------------------------------------------------------------

phi_src = Coefficient(Va)
theta_src = Coefficient(Qa)

phi_proj_trial = TrialFunction(V)
phi_proj_test = TestFunction(V)

theta_proj_trial = TrialFunction(Q)
theta_proj_test = TestFunction(Q)

a_phi_proj = inner(phi_proj_trial, phi_proj_test) * dx
L_phi_proj = inner(phi_src, phi_proj_test) * dx

a_theta_proj = theta_proj_trial * theta_proj_test * dx
L_theta_proj = theta_src * theta_proj_test * dx


# -------------------------------------------------------------------------
# Hessian metric for drag sensitivity
#
# Legacy DOLFIN equivalent:
#   PhiComp = FunctionSpace(mesh, "CG", 3)
#   phi_x_fcn = project(phi[0], PhiComp)
#
#   Tspace = TensorFunctionSpace(mesh, "DG", 0)
#   H_phi_x = project(grad(grad(phi_x_fcn)), Tspace)
# -------------------------------------------------------------------------

PhiCompEl = element(
    "Lagrange",
    "triangle",
    3,
    lagrange_variant=LagrangeVariant.equispaced,
)

TEl = element(
    "DG",
    "triangle",
    0,
    shape=(2, 2),
)

PhiComp = FunctionSpace(mesh, PhiCompEl)
Tspace = FunctionSpace(mesh, TEl)

# Project x-component of adjoint velocity to scalar CG3
phi_for_x = Coefficient(Va)

phi_x_trial = TrialFunction(PhiComp)
phi_x_test = TestFunction(PhiComp)

a_phi_x_proj = phi_x_trial * phi_x_test * dx
L_phi_x_proj = phi_for_x[0] * phi_x_test * dx

# Project Hessian to DG0 tensor space
phi_x_src = Coefficient(PhiComp)

H_trial = TrialFunction(Tspace)
H_test = TestFunction(Tspace)

a_H_phi_x = inner(H_trial, H_test) * dx
L_H_phi_x = inner(grad(grad(phi_x_src)), H_test) * dx


# DG0El = element("DG", "triangle", 0)
# WDG = FunctionSpace(mesh, DG0El)
# elm_drag = TestFunction(WDG)
#
# n = FacetNormal(mesh)
#
# u_drag = Coefficient(V)
# p_drag = Coefficient(Q)
# drag_dir = Coefficient(V)
#
# J_drag_local = elm_drag * bb * inner(grad(u_drag) * n - p_drag * n, drag_dir) * ds


DG0El = element("DG", "triangle", 0)
Rspace = FunctionSpace(mesh, DG0El)
elm_drag = TestFunction(Rspace)

n = FacetNormal(mesh)

u_drag = Coefficient(V)
p_drag = Coefficient(Q)
drag_dir = Coefficient(V)

J_drag_viscous_local = (
        elm_drag * bb * inner(grad(u_drag) * n, drag_dir) * ds
)

J_drag_pressure_local = (
        elm_drag * bb * inner(-p_drag * n, drag_dir) * ds
)

J_drag_total_local = (
        elm_drag * bb * inner(grad(u_drag) * n - p_drag * n, drag_dir) * ds
)


# Exported forms
forms = [
    a,
    L,
    a_adj,
    L_adj,
    a_phi_proj,
    L_phi_proj,
    a_theta_proj,
    L_theta_proj,
    a_phi_x_proj,
    L_phi_x_proj,
    a_H_phi_x,
    L_H_phi_x,
    # J_drag_local
    J_drag_viscous_local,
    J_drag_pressure_local,
    J_drag_total_local
]