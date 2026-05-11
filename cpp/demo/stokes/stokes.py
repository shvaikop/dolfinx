from basix import LagrangeVariant
from basix.ufl import element, mixed_element
from ufl import (
    CellDiameter,
    Coefficient,
    Constant,
    FunctionSpace,
    Mesh,
    TestFunctions,
    TrialFunctions,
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

forms = [a, L, a_adj, L_adj]
