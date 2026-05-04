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

# Taylor-Hood elements: P2 velocity, P1 pressure
VE = element("Lagrange", "triangle", 2, shape=(2,))
QE = element("Lagrange", "triangle", 1)
WE = mixed_element([VE, QE])

W = FunctionSpace(mesh, WE)
V = FunctionSpace(mesh, VE)
Q = FunctionSpace(mesh, QE)

u, p = TrialFunctions(W)
v, q = TestFunctions(W)

# Coefficients
f = Coefficient(V)
uin = Coefficient(V)

# Boundary selector functions evaluated on ds
ib = Coefficient(Q)  # inflow boundary x = 0
wb = Coefficient(Q)  # walls/obstacle boundaries, excluding inlet/outlet

C = Constant(mesh)

h = CellDiameter(mesh)
gamma = C / h

# Linear Stokes residual split into a == L:
#
# residual =
#   - p div(v) dx
#   + inner(grad(u), grad(v)) dx
#   + div(u) q dx
#   + gamma * (ib * inner(u - uin, v) + wb * inner(u, v)) ds
#   - inner(f, v) dx
#
# Therefore:
a = (
        -p * div(v) * dx
        + inner(grad(u), grad(v)) * dx
        + div(u) * q * dx
        + gamma * (ib * inner(u, v) + wb * inner(u, v)) * ds
)

L = inner(f, v) * dx + gamma * ib * inner(uin, v) * ds
