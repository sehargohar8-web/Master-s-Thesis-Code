"""
clean_mesh.py

Clean a 3D mesh by removing floating pieces (disconnected islands),
degenerate faces, duplicate/unreferenced vertices, and optionally
tiny surface fragments below a size threshold.

Requires: trimesh (pip install trimesh)
Optional: networkx (speeds up / enables connected-components on some meshes)

Usage:
    python clean_mesh.py input.obj output.obj
    python clean_mesh.py input.stl output.stl --keep largest
    python clean_mesh.py input.ply output.ply --keep top:3 --min-faces 20
"""

import argparse
import sys

import numpy as np
import trimesh


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(
            f"Loaded object is not a single Trimesh (got {type(mesh)}). "
            "If your file is a scene with multiple parts, they will be "
            "concatenated automatically."
        )
    return mesh


def basic_cleanup(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Standard hygiene: remove NaNs/infs, degenerate & duplicate faces,
    unreferenced vertices, duplicate vertices, and fix winding/normals."""
    mesh.remove_infinite_values()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def filter_components(
    mesh: trimesh.Trimesh,
    keep: str = "largest",
    min_faces: int = 0,
    min_area_fraction: float = 0.0,
) -> trimesh.Trimesh:
    """
    Split the mesh into connected components ("islands") and keep only
    the ones that matter, discarding small floating fragments.

    keep:
        "largest"   -> keep only the single biggest component (by face count)
        "top:N"     -> keep the N largest components
        "all"       -> keep every component that passes the thresholds below
    min_faces:
        drop any component with fewer faces than this (ignored for "largest")
    min_area_fraction:
        drop any component whose surface area is below this fraction of the
        total mesh area (e.g. 0.01 = must be at least 1% of total area)
    """
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        return mesh

    components = sorted(components, key=lambda c: len(c.faces), reverse=True)
    total_area = sum(c.area for c in components)

    if keep == "largest":
        selected = [components[0]]
    elif keep.startswith("top:"):
        n = int(keep.split(":")[1])
        selected = components[:n]
    elif keep == "all":
        selected = [
            c
            for c in components
            if len(c.faces) >= min_faces
            and (total_area == 0 or c.area / total_area >= min_area_fraction)
        ]
        if not selected:  # safety net: never return an empty mesh
            selected = [components[0]]
    else:
        raise ValueError(f"Unknown keep mode: {keep!r}")

    print(
        f"  Found {len(components)} connected components "
        f"({[len(c.faces) for c in components]} faces each); "
        f"keeping {len(selected)}."
    )

    cleaned = trimesh.util.concatenate(selected)
    return cleaned


def clean(
    input_path: str,
    output_path: str,
    keep: str = "largest",
    min_faces: int = 0,
    min_area_fraction: float = 0.0,
):
    print(f"Loading {input_path} ...")
    mesh = load_mesh(input_path)
    print(f"  Original: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")

    mesh = basic_cleanup(mesh)
    mesh = filter_components(
        mesh, keep=keep, min_faces=min_faces, min_area_fraction=min_area_fraction
    )
    # Re-run hygiene after concatenation (removes any now-unreferenced verts)
    mesh = basic_cleanup(mesh)

    print(f"  Cleaned:  {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
    print(f"Saving to {output_path} ...")
    mesh.export(output_path)
    print("Done.")


def parse_args():
    p = argparse.ArgumentParser(description="Remove floating pieces / debris from a mesh.")
    p.add_argument("input", help="Path to input mesh (.obj, .stl, .ply, .glb, ...)")
    p.add_argument("output", help="Path to write cleaned mesh")
    p.add_argument(
        "--keep",
        default="largest",
        help='"largest" (default), "top:N" (e.g. top:3), or "all" '
        "(all components passing --min-faces / --min-area-fraction)",
    )
    p.add_argument(
        "--min-faces",
        type=int,
        default=0,
        help="With --keep all: drop components with fewer faces than this",
    )
    p.add_argument(
        "--min-area-fraction",
        type=float,
        default=0.0,
        help="With --keep all: drop components smaller than this fraction "
        "of total surface area (0.01 = 1%%)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        clean(
            args.input,
            args.output,
            keep=args.keep,
            min_faces=args.min_faces,
            min_area_fraction=args.min_area_fraction,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
