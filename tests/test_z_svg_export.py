from xml.etree import ElementTree as ET

import numpy as np
import pytest

from unit_cell_gui import Atom, AtomComponent, Polyhedron, Scene, UnitCellViewer
from unit_cell_gui._ucg_native import SvgVisibility, svg_order


def plane(depth):
    return [[x, y, depth(x)] for x, y in ((0., 0.), (4., 0.), (4., 4.), (0., 4.))]


def test_svg_opaque_overlap_and_ink_depth_over_atoms():
    visible = SvgVisibility([(True, [plane(lambda x: 2.)])])
    assert visible.clip([plane(lambda x: 1.)]) == []
    assert visible.clip([plane(lambda x: 3.)]) is None
    assert visible.clip([plane(lambda x: 3.)], atom_limit=[0., 0., 1.]) == []
    fragments = visible.clip([plane(lambda x: x)])
    assert fragments
    assert min(point[0] for part in fragments for point in part) == pytest.approx(2.)


def test_svg_transparency_splits_crossing_planes():
    pieces = svg_order([plane(lambda x: x), plane(lambda x: 2.)])
    for x, expected in ((1., [0, 1]), (3., [1, 0])):
        assert [owner for owner, part in pieces
                if min(p[0] for p in part) < x < max(p[0] for p in part)] == expected


def test_svg_transparency_ignores_crossings_outside_projected_overlap():
    first = plane(lambda x: x)
    second = [[x, y + 6., z] for x, y, z in plane(lambda x: 2.)]
    pieces = svg_order([first, second])
    assert len(pieces) == 2
    assert dict(pieces) == {0: first, 1: second}


def test_svg_transparency_reuses_opaque_mask_after_splitting():
    visibility = SvgVisibility([(True, [plane(lambda x: 1.)])])
    pieces = visibility.order_translucent([
        (plane(lambda x: x), None),
        (plane(lambda x: 2.), None),
        (plane(lambda x: 0.), None),
    ])
    assert {owner for owner, _ in pieces} == {0, 1}
    for x, expected in ((.5, [1]), (1.5, [0, 1]), (3., [1, 0])):
        assert [owner for owner, regions in pieces if any(
            min(p[0] for p in region) < x < max(p[0] for p in region) for region in regions
        )] == expected


def test_svg_contact_batch_clips_a_curve_by_depth():
    visible = SvgVisibility([(True, [plane(lambda x: 2.)])])
    # Depth varies with the cosine, so only the right half of the curve is in front.
    curve = [2., 2., 2., 1., 0., 1., 0., 1., 0., 0., 2. * np.pi]
    back = [*curve]
    back[2] = 0.
    front = [*curve]
    front[2] = 4.
    masks = visible.clip_arcs(np.array([curve, back, front], dtype="<f8").tobytes(), .2, 0.)
    assert masks[0]
    assert min(p[0] for polygon in masks[0] for p in polygon) > 1.8
    assert max(p[0] for polygon in masks[0] for p in polygon) > 3.
    assert masks[1:] == [[], None]


def test_svg_public_method_preserves_view_and_occupancy(tmp_path):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    component = AtomComponent('site', 'Ta3', 'Ta', .203, '#a641bc', .4)
    scene = Scene((Atom('site', 'Ta3', (component,)),), [[0., 0., 0.]],
                  [], [], [], np.eye(3), base_radius=1.)
    viewer = UnitCellViewer()
    try:
        viewer.resize(560, 420)
        viewer.set_scene(scene)
        for engraving in (False, True):
            viewer.set_display_options(engraving=engraving, show_cell=False, show_basis=False)
            path = tmp_path / f"{engraving}.svg"
            viewer.save_svg(path)
            drawing = ET.parse(path).getroot()
            assert drawing.attrib['viewBox'] == '0 0 560 420'
            assert not drawing.findall('.//{*}image')
            if engraving:
                atom, = drawing.findall("./{*}g[@data-layer='atom-fills']")
                assert len(atom.findall('./{*}circle')) == 1
                assert not drawing.findall('./{*}rect')
            else:
                atom, = drawing.findall("./{*}g[@data-layer='atoms']")
                assert len(drawing.findall('./{*}rect')) == 1
                assert len(atom.findall('./{*}path')) == 2
                assert len(drawing.findall('./{*}defs/{*}radialGradient')) == 2
    finally:
        viewer.close()
        app.processEvents()


def test_svg_engraving_puts_whole_white_shapes_behind_ink(tmp_path):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    component = AtomComponent('site', 'Ta3', 'Ta', .203, '#a641bc', .4)
    atoms = (Atom('site', 'Ta3', (component,)),) * 2
    tetrahedron = Polyhedron(
        [0., 0., 0.],
        [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.], [0., 0., -1.]],
        ((0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)),
        'site', 'Ta3', (component,),
    )
    scene = Scene(atoms, [[0., 0., 0.], [0., 0., 1.]],
                  [], [], [], np.eye(3), (tetrahedron,), base_radius=2.)
    viewer = UnitCellViewer()
    try:
        viewer.resize(560, 420)
        viewer.set_scene(scene)
        viewer.set_orientation(np.eye(3))
        viewer.set_display_options(engraving=True, show_cell=False, show_basis=False,
                                   show_polyhedra=True)
        path = tmp_path / "engraving.svg"
        viewer.save_svg(path)
        root = ET.parse(path).getroot()
        faces, = root.findall("./{*}g[@data-layer='polyhedron-fills']")
        atoms, = root.findall("./{*}g[@data-layer='atom-fills']")
        assert faces.get('fill') == atoms.get('fill') == '#ffffff'
        assert len(faces.findall('./{*}path')) == 1
        assert len(atoms.findall('./{*}circle')) == 2
        assert all('clip-path' not in node.attrib for group in (faces, atoms) for node in group.iter())
        layers = [node.get('data-layer') for node in root]
        assert layers.index('polyhedron-fills') < layers.index('atom-fills') < layers.index('atom-outlines')
        assert 'polyhedron-edges' in layers
        assert not root.findall('./{*}rect')
    finally:
        viewer.close()
        app.processEvents()
