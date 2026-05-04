import gmsh
import meshio
import numpy as np

L = 4.0
H = 4.0

xc = 1.0
yc = 2.0
rc = 0.2

mesh_size = 0.12

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)

model = gmsh.model
model.add("stokes_drag")

rect = model.occ.addRectangle(0.0, 0.0, 0.0, L, H)
circle = model.occ.addDisk(xc, yc, 0.0, rc, rc)

domain, _ = model.occ.cut([(2, rect)], [(2, circle)])
model.occ.synchronize()

surfaces = [tag for dim, tag in model.getEntities(2)]
model.addPhysicalGroup(2, surfaces, tag=1)
model.setPhysicalName(2, 1, "fluid")

for dim, tag in model.getEntities(0):
    model.mesh.setSize([(dim, tag)], mesh_size)

model.mesh.generate(2)
gmsh.write("stokes_drag_mesh.msh")
gmsh.finalize()

msh = meshio.read("stokes_drag_mesh.msh")

triangle_cells = None

for cell_block in msh.cells:
    if cell_block.type == "triangle":
        triangle_cells = cell_block.data
        break

if triangle_cells is None:
    raise RuntimeError("No triangle cells found in the Gmsh mesh.")

points_2d = msh.points[:, :2]

meshio.write(
    "stokes_drag_mesh.xdmf",
    meshio.Mesh(
        points=points_2d,
        cells=[("triangle", triangle_cells)]
    )
)