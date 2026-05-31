import argparse
import gmsh
import meshio


parser = argparse.ArgumentParser(
    description="Convert a Gmsh .msh filename to .h5, .xdmf mesh"
)

parser.add_argument(
    "--mesh-filename",
    type=str,
    default="stokes_mesh.msh",
    help="Gmsh filename (.msh)"
)

parser.add_argument(
    "--output-base-filename",
    type=str,
    default="stokes_mesh",
    help="Base filename for the converted mesh filenames"
)

args = parser.parse_args()

mesh_filename = args.mesh_filename
basename = args.output_base_filename

msh = meshio.read(mesh_filename)

triangle_cells = None

for cell_block in msh.cells:
    if cell_block.type == "triangle":
        triangle_cells = cell_block.data
        break

if triangle_cells is None:
    raise RuntimeError("No triangle cells found in the Gmsh mesh.")

points_2d = msh.points[:, :2]

xdmf_filename = f"{basename}.xdmf"
meshio.write(
    xdmf_filename,
    meshio.Mesh(
        points=points_2d,
        cells=[("triangle", triangle_cells)],
    ),
)