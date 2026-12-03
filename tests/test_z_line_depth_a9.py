"""Depth-corrected line rendering and live caller-owned ink settings."""
import os
from unittest.mock import patch
import numpy as np
import pytest
from unit_cell_gui import DisplayOptions


def test_ink_settings_defaults_and_validation():
    defaults=DisplayOptions()
    assert (defaults.hatch_antialiasing,defaults.hatch_width_px,defaults.polyhedron_edge_width_px)==('classic',.75,1.575)
    opts=DisplayOptions(hatch_antialiasing='coverage',hatch_width_px=1.9,polyhedron_edge_width_px=2.95)
    assert (opts.hatch_width_px,opts.polyhedron_edge_width_px)==(1.9,2.95)
    with pytest.raises(ValueError): DisplayOptions(hatch_antialiasing='thin')
    for key in ('hatch_width_px','polyhedron_edge_width_px'):
        for value in (0,-1,float('nan'),float('inf')):
            with pytest.raises(ValueError): DisplayOptions(**{key:value})


@pytest.mark.parametrize('hatch_backend', ['glsl', 'python'])
@pytest.mark.parametrize('atom_backend', ['glsl', 'mesh'])
def test_grazing_face_ink_cannot_advance_through_an_atom(hatch_backend, atom_backend, monkeypatch):
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    import shiboken6
    from unit_cell_gui import Atom, AtomComponent, Polyhedron, Scene, UnitCellViewer

    oxygen = AtomComponent('O', 'O', 'O', 1., '#efefef', .44)
    potassium = AtomComponent('K', 'K', 'K', 1., '#999999', .25)

    def scene(face_depth):
        half_width = .005
        corners = np.array([[-half_width, -.75, face_depth - .6],
                            [half_width, -.75, face_depth + .6],
                            [half_width, .75, face_depth + .6],
                            [-half_width, .75, face_depth - .6]])
        face = Polyhedron(corners.mean(axis=0) - [0., 0., .1], corners,
                          ((0, 1, 2, 3),), 'K', 'K', (potassium,))
        return Scene((Atom('O', 'O', (oxygen,)),), [[0., 0., 0.]], [], [], [],
                     np.eye(3), (face,), 2.)

    def pixels(view):
        image = view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
        assert view.opengl_error is None and not image.isNull()
        return np.frombuffer(image.bits(), np.uint8, count=image.sizeInBytes()).copy().reshape(
            image.height(), image.width(), 4
        )

    monkeypatch.setenv('UNIT_CELL_GUI_HATCH_BACKEND', hatch_backend)
    monkeypatch.setenv('UNIT_CELL_GUI_ATOM_BACKEND', atom_backend)
    app = QApplication.instance() or QApplication([])
    if app.platformName() in ('offscreen', 'minimal'):
        pytest.skip('OpenGL display required')
    view = UnitCellViewer()
    try:
        view.resize(640, 640)
        view.set_scene(scene(-.8))
        view.set_orientation(np.eye(3))
        view.set_display_options(engraving=True, show_atoms=True, show_polyhedra=True,
                                 show_bonds=False, show_basis=False, show_cell=False)
        view.show()
        app.processEvents()
        if hatch_backend == 'glsl':
            assert view._hatch_gpu_program and view.hatch_gpu_error is None

        view.set_display_options(show_polyhedra=False)
        atom_only = pixels(view)
        view.set_display_options(show_polyhedra=True)
        behind = pixels(view)
        y, x = np.array(behind.shape[:2]) // 2
        interior = np.s_[y - 25:y + 25, x - 25:x + 25, :3]
        np.testing.assert_array_equal(behind[interior], atom_only[interior])
        assert np.any(behind != atom_only)

        view.set_scene(scene(1.3), reset_camera=False)
        in_front = pixels(view)
        assert np.any(in_front[interior] < atom_only[interior])
    finally:
        view.close()
        shiboken6.delete(view)
        app.processEvents()


def real_scene(occluder=False):
    from test_z_hatching_a8 import cases,geometry
    from unit_cell_gui import Atom,AtomComponent,Polyhedron,Scene
    data=next(p for p in cases() if p['index']==35)
    obj,v,vis,ns,N=geometry(data);v=v-v.mean(axis=0)
    c=AtomComponent('K:2','K2','K',1.,'#999999',.3)
    o=AtomComponent('O:1','O','O',1.,'#eeeeee',.15)
    poly=Polyhedron(np.zeros(3),v,obj.faces,'K:2','K2',(c,))
    centers=list(v);atoms=[Atom('O:1','O',(o,)) for _ in centers]
    if occluder:
        oc=AtomComponent('O:2','O2','O',1.,'#eeeeee',.55)
        centers.append([0.,0.,3.8]);atoms.append(Atom('O:2','O2',(oc,)))
    return Scene(tuple(atoms),np.array(centers),np.empty((0,2),int),np.empty((0,3)),np.empty((0,2),int),np.eye(3),(poly,),4.5)


def test_real_ink_modes_zoom_and_live_settings():
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QImage
    import shiboken6
    from unit_cell_gui import UnitCellViewer
    app=QApplication.instance() or QApplication([])
    if app.platformName() in ('offscreen','minimal'):pytest.skip('OpenGL display required')
    views=[];frames={}
    def pixels(v):
        image=v.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
        assert v.opengl_error is None and not image.isNull()
        return np.frombuffer(image.bits(),np.uint8,count=image.sizeInBytes()).copy().reshape(image.height(),image.width(),4)
    try:
        for backend in ('glsl','python'):
            with patch.dict(os.environ,{'UNIT_CELL_GUI_HATCH_BACKEND':backend}):
                v=UnitCellViewer();views.append(v);v.resize(640,640);v.set_scene(real_scene(True))
                v.set_display_options(engraving=True,show_polyhedra=True,show_bonds=False,show_cell=False,show_basis=False,hatch_grip=0)
                v.set_orientation(np.eye(3));v.show();app.processEvents()
            if backend=='glsl':assert v._hatch_gpu_program and v.hatch_gpu_error is None
            for zoom in (1.,.5,.25):
                v.zoom=zoom;v._hatch_dirty=True;v._atom_outline_dirty=True
                v.set_display_options(hatch_antialiasing='classic',hatch_width_px=.75,polyhedron_edge_width_px=1.575)
                classic=pixels(v);count=v._hatch_count;assert count>0
                with patch.object(v,'_rebuild_hatch_cache',side_effect=AssertionError('ink-only settings must not rebuild hatches')),patch.object(v,'_rebuild_gpu_cache',side_effect=AssertionError('ink-only settings must not rebuild faces')):
                    v.set_display_options(hatch_antialiasing='coverage');coverage=pixels(v)
                    assert not np.array_equal(classic,coverage) and v._hatch_count==count
                    v.set_display_options(hatch_width_px=1.9,polyhedron_edge_width_px=2.95);wide=pixels(v)
                    assert not np.array_equal(wide,coverage)
                    v.set_display_options(hatch_antialiasing='classic',hatch_width_px=.75,polyhedron_edge_width_px=1.575)
                    np.testing.assert_array_equal(classic,pixels(v))
                frames[backend,zoom]=classic
        for zoom in (1.,.5,.25):
            d=np.abs(frames['glsl',zoom].astype(np.int16)-frames['python',zoom].astype(np.int16))[:,:,:3]
            assert d.mean()<.15
            assert np.any(d>10,axis=2).mean()<.005
    finally:
        for v in views:v.close();shiboken6.delete(v)
        app.processEvents()
