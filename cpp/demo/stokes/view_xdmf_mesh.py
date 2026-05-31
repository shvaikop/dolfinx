#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import gmsh
import meshio
import numpy as np


def resolve_xdmf_path(path: Path) -> Path:
    if path.suffix == ".xdmf":
        return path

    if path.suffix == ".h5":
        xdmf_path = path.with_suffix(".xdmf")
        if not xdmf_path.exists():
            raise FileNotFoundError(
                f"Cannot open {path} directly. Expected matching file: {xdmf_path}"
            )
        return xdmf_path

    raise ValueError("Expected a .xdmf or .h5 file.")


def get_triangle_cells(mesh: meshio.Mesh) -> np.ndarray:
    triangles = []

    for block in mesh.cells:
        if block.type == "triangle":
            triangles.append(block.data)

    if not triangles:
        raise RuntimeError("No triangle cells found in the mesh.")

    return np.vstack(triangles)


def create_gmsh_model_from_meshio(mesh: meshio.Mesh, name: str) -> None:
    points = np.asarray(mesh.points, dtype=float)
    triangles = get_triangle_cells(mesh).astype(np.int64)

    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(points.shape[0])])

    if points.shape[1] != 3:
        raise RuntimeError(f"Expected 2D or 3D points, got shape {points.shape}")

    max_cell_index = int(triangles.max())
    n_points = points.shape[0]

    if max_cell_index >= n_points:
        raise RuntimeError(
            "The XDMF read produced invalid connectivity:\n"
            f"  number of points = {n_points}\n"
            f"  maximum cell node index = {max_cell_index}\n"
            "This means the reader/conversion did not load the matching geometry correctly."
        )

    gmsh.model.add(name)

    # Add one discrete surface
    surface_tag = 1
    gmsh.model.addDiscreteEntity(2, surface_tag)

    # Gmsh node tags are 1-based
    node_tags = np.arange(1, n_points + 1, dtype=np.uint64)
    coords = points.reshape(-1)

    gmsh.model.mesh.addNodes(
        2,
        surface_tag,
        node_tags.tolist(),
        coords.tolist(),
    )

    # Gmsh triangle element type = 2
    element_type = 2
    num_triangles = triangles.shape[0]
    element_tags = np.arange(1, num_triangles + 1, dtype=np.uint64)

    # Convert zero-based meshio indices to one-based Gmsh node tags
    element_node_tags = (triangles + 1).reshape(-1)

    gmsh.model.mesh.addElementsByType(
        surface_tag,
        element_type,
        element_tags.tolist(),
        element_node_tags.tolist(),
    )

    gmsh.model.mesh.createEdges()
    gmsh.model.mesh.createFaces()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh_file", type=Path, help="Path to .xdmf or .h5 file")
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save the converted .msh file",
    )

    args = parser.parse_args()

    try:
        xdmf_path = resolve_xdmf_path(args.mesh_file)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    if not xdmf_path.exists():
        print(f"Error: file does not exist: {xdmf_path}")
        sys.exit(1)

    print(f"Reading mesh from: {xdmf_path}")

    mesh = meshio.read(xdmf_path)

    print(f"Points: {len(mesh.points)}")
    for block in mesh.cells:
        print(f"Cell block: {block.type}, count = {len(block.data)}")

    gmsh.initialize()

    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("Mesh.ColorCarousel", 0)

        gmsh.option.setColor("Mesh.Color.Triangles", 230, 230, 230)
        gmsh.option.setColor("Mesh.Color.Lines", 0, 0, 0)

        create_gmsh_model_from_meshio(mesh, xdmf_path.stem)

        if args.save is not None:
            gmsh.write(str(args.save))
            print(f"Saved converted mesh to: {args.save}")

        gmsh.fltk.run()

    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main()