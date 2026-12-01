"""Check the Rust CPU geometry and GPU records against the a9 reference."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from test_unit_cell_gui import rotation, sample_scene
from test_z_hatching_a8 import cases, geometry
from unit_cell_gui import Polyhedron, UnitCellViewer, _native_hatching, opengl_viewer
from unit_cell_gui._face_hatching import face_segments
from unit_cell_gui._gpu_hatching import _pack_plans_reference, pack_plans
from unit_cell_gui._ucg_native import HatchGeometry, hatch_divisions
from unit_cell_gui.hatching import hatch_division_count
from unit_cell_gui.view_helpers import _polyhedron_hatches, _polyhedron_hatches_reference


def test_native_density_matches_normalized_python_counts():
    for depths in ([0.25], [2.0, 2.0 + 1e-13], [1.0, -5.0, 0.0, -1.0, -4.0]):
        extent = max(depths) - min(depths)
        for density in (0, 4, 17, 22, 42, 100):
            for grip in (0, 24, 50, 100):
                expected = [
                    hatch_division_count(0.5 if extent < 1e-12 else (max(depths) - z) / extent,
                                         density, grip)
                    for z in depths
                ]
                assert hatch_divisions(depths, density, grip) == expected
    assert hatch_divisions([], 22, 50) == []


def test_native_k2_geometry_and_gpu_records_match_reference():
    assert _native_hatching.HatchGeometry is HatchGeometry
    for case in cases():
        poly, vertices, visible, normals, divisions = geometry(case)
        native = _native_hatching.geometry(poly, vertices, visible, normals)
        expected = face_segments(poly, vertices, visible, normals, divisions)
        actual = dict(native.segments(divisions))
        assert list(actual) == list(expected), case["index"]
        for index in expected:
            np.testing.assert_allclose(actual[index], expected[index], atol=1e-10, rtol=0,
                                       err_msg=f'K2 {case["index"]}, face {index}')
        args = (poly, vertices, [], visible, normals, divisions, 0.001)
        records, faces, maximum = pack_plans(*args)
        reference, expected_faces, expected_maximum = _pack_plans_reference(*args)
        assert (faces, maximum) == (expected_faces, expected_maximum)
        np.testing.assert_allclose(records, reference, atol=1e-7, rtol=1e-7)


def frontal_octahedron():
    normal = np.ones(3) / np.sqrt(3)
    horizontal = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    return np.array([horizontal, np.cross(normal, horizontal), normal])


def test_native_octahedron_preserves_families_and_fans():
    poly = sample_scene().polyhedra[0]

    def project(p):
        return QPointF(259.0 + p[0] * 76.0, 231.0 - p[1] * 76.0)

    def coords(lines):
        return [[(p.x(), p.y()) for p in line] for line in lines]

    for pose in (np.eye(3), frontal_octahedron(), rotation(0, 17) @ rotation(1, 33),
                 np.diag([-1.0, 1.0, 1.0])):
        vertices = poly.vertices @ pose.T
        normals = {}
        for index, face in enumerate(poly.faces):
            a, b, c = vertices[list(face)]
            normal = np.cross(b - a, c - a)
            normals[index] = normal / np.linalg.norm(normal)
        visible = [i for i, n in normals.items() if n[2] > 1e-9]
        projected = [project(p) for p in vertices]
        args = (poly, vertices, projected, visible, normals, 13)
        actual = _polyhedron_hatches(*args, project)
        expected = _polyhedron_hatches_reference(*args, project)
        for index in visible:
            np.testing.assert_allclose(coords(actual[index]), coords(expected[index]), atol=1e-10, rtol=0)
        records, faces, maximum = pack_plans(*args, 0.001)
        reference, expected_faces, expected_maximum = _pack_plans_reference(*args, 0.001)
        assert (faces, maximum) == (expected_faces, expected_maximum)
        np.testing.assert_allclose(records, reference, atol=1e-7, rtol=1e-7)


def test_native_hatching_matches_a9_framebuffers():
    app = QApplication.instance() or QApplication([])
    if app.platformName() in {"offscreen", "minimal"}:
        pytest.skip("OpenGL display required")

    data = next(p for p in cases() if p["index"] == 35)
    poly, vertices, _, _, _ = geometry(data)
    scene = sample_scene()
    octahedron = scene.polyhedra[0]
    offset = np.array([0.55, 0.2, 0.65])
    k2 = Polyhedron(offset, vertices - vertices.mean(axis=0) + offset,
                    poly.faces, "K:2", "K2", octahedron.components)
    scene = replace(scene, polyhedra=(octahedron, k2))

    def capture(native_geometry):
        frames = []
        with (
            patch.dict("os.environ", {"UNIT_CELL_GUI_HATCH_BACKEND": "glsl"}),
            patch.object(_native_hatching, "HatchGeometry", native_geometry),
            patch.object(opengl_viewer, "hatch_divisions", hatch_divisions if native_geometry else None),
        ):
            view = UnitCellViewer()
            try:
                view.resize(540, 420)
                view.set_scene(scene)
                view.set_display_options(engraving=True, show_polyhedra=True,
                                         show_atoms=False, show_cell=False, show_basis=False)
                view.show()
                for pose in (np.eye(3), frontal_octahedron(), rotation(0, 23) @ rotation(1, 37)):
                    view.set_orientation(pose)
                    for style in ("classic", "coverage"):
                        view.set_display_options(hatch_antialiasing=style,
                                                 hatch_width_px=0.85, polyhedron_edge_width_px=1.45)
                        app.processEvents()
                        image = view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
                        assert view.opengl_error is None and view.hatch_gpu_error is None
                        assert view._hatch_gpu_program and view._hatch_count > 0
                        assert not image.isNull()
                        pixels = np.frombuffer(image.bits(), np.uint8, count=image.sizeInBytes())
                        frames.append(pixels.reshape(image.height(), image.width(), 4).copy())
            finally:
                view.close()
                shiboken6.delete(view)
                app.processEvents()
        return frames

    a9 = capture(None)
    native = capture(HatchGeometry)
    # Validate that the selected AA modes produced different ink in both runs.
    assert not np.array_equal(a9[0], a9[1])
    for actual, expected in zip(native, a9):
        np.testing.assert_array_equal(actual, expected)
