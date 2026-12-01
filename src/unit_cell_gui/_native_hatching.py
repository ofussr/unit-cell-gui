"""Convert viewer geometry at the Rust hatching boundary."""
import numpy as np

try:
    from ._ucg_native import HatchGeometry, hatch_divisions
except ImportError:
    HatchGeometry = hatch_divisions = None


def geometry(polyhedron, vertices, visible, normals):
    return HatchGeometry(
        np.asarray(getattr(polyhedron, "vertices", vertices), dtype=float).tolist(),
        np.asarray(vertices, dtype=float).tolist(),
        polyhedron.faces,
        list(visible),
        [np.asarray(normals[i], dtype=float).tolist() if i in normals else None for i in range(len(polyhedron.faces))],
        polyhedron.coordination_number,
    )


def projected_points(projected):
    return [(point.x(), point.y()) for point in projected]
