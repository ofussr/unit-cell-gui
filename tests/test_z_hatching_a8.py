"""Regression on real 15-vertex K2 geometry captured in XRD Combine a7."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from unit_cell_gui._face_hatching import (face_segments,_normalize_hatch_geometry,edge_marks,edge_loss,edge_weight,_triangle_dependent,triangle)
from unit_cell_gui._gpu_hatching import pack_plans


def cases():
    return json.loads(Path(__file__).with_name('hatching_k2_diagnostic.json').read_text())


def geometry(p):
    v=np.array(p['camera_vertices']); world=np.array(p['vertices'])
    obj=SimpleNamespace(faces=tuple(tuple(f) for f in p['faces']),vertices=world,coordination_number=len(v))
    ns={int(i):np.array(n) for i,n in p['normals'].items()}
    return obj,v,p['visible_faces'],ns,p['N']


def test_captured_k2_fan_and_gpu():
    for p in cases():
        obj,v,vis,ns,N=geometry(p); old=v.copy(); world=obj.vertices.copy(); faces=obj.faces
        poly,w,vv,nn,original=_normalize_hatch_geometry(obj,v,vis,ns)
        assert len(w)==13 and len(v)==15
        # Independently identify the two disjoint short edges in world space.
        from itertools import combinations
        pairs=[(a,b) for a,b in combinations(range(len(world)),2)
               if np.linalg.norm(world[a]-world[b])<.01]
        assert len(pairs)==2 and len({j for pair in pairs for j in pair})==4
        expected_vertices=[(v[a]+v[b])/2 for a,b in pairs]
        expected_vertices.extend(v[j] for j in range(len(v)) if all(j not in pair for pair in pairs))
        for point in expected_vertices:
            assert np.min(np.linalg.norm(w-point,axis=1))<1e-10
        h=face_segments(obj,v,vis,ns,N)
        near=max({j for i in vv for j in poly.faces[i]},key=lambda j:w[j,2]); pentagons=0
        for i in vv:
            f=poly.faces[i]
            if near not in f:continue
            k=f.index(near);a=w[near];b,c=w[f[(k+1)%len(f)]],w[f[k-1]]
            expected=np.array([(a+t*(b-a),a+t*(c-a)) for t in np.arange(1,N+1)/(N+1)])
            actual=np.array(h[original[i]][:N]);
            if np.linalg.norm(actual[0,0]-expected[0,0])>np.linalg.norm(actual[0,1]-expected[0,0]):actual=actual[:,::-1]
            np.testing.assert_allclose(actual,expected,atol=1e-10)
            if len(f)==3:assert len(h[original[i]])==N
            elif len(f) in (4,5):np.testing.assert_allclose(h[original[i]][N],[b,c],atol=1e-10)
            if len(f)==5:
                assert len(obj.faces[original[i]])==6
                pentagons+=1
        assert pentagons==1
        assert max(map(len,h.values()))<4*N+1
        records,nf,_=pack_plans(obj,v,[],vis,ns,N,.001)
        items=[(i,s) for i,s in h.items() if s];assert len(items)==nf
        for k,(i,s) in enumerate(items):
            start,n,count,_=records[3*k];assert int(count)==len(s)
            np.testing.assert_allclose(records[int(start):int(start+n),:3],np.asarray(s).reshape(-1,3)+ns[i]*.001,atol=6e-7)
        np.testing.assert_array_equal(v,old);np.testing.assert_array_equal(obj.vertices,world);assert obj.faces==faces


def test_captured_polyhedron_35_both_neighbor_edges():
    p=next(p for p in cases() if p['index']==35)
    obj,v,vis,ns,N=geometry(p); poly,w,vv,nn,orig=_normalize_hatch_geometry(obj,v,vis,ns)
    h=face_segments(obj,v,vis,ns,N); i=orig.index(11); f=poly.faces[i]
    neighbors=[]
    for j in vv:
        e=sorted(set(f)&set(poly.faces[j]))
        if i!=j and len(e)==2:
            a,b=w[e];m=edge_marks(h[orig[j]],a,b);actual=edge_marks(h[11],a,b)
            neighbors.append((len(m),len(actual),edge_loss(m,actual)))
    assert sorted((a,b) for a,b,_ in neighbors)==[(12,19),(19,19)]
    assert next(loss for a,b,loss in neighbors if a==19)==0
    assert len(h[11])==19


def test_dependent_triangle_can_choose_side_against_transport():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    t=np.arange(1,9)/9
    ns=[((0,1),1.,t,1),((0,2),1.,t,2)]
    actual=_triangle_dependent(v,(0,1,2),ns,np.array([1.,0.,0.]),8)
    np.testing.assert_allclose(actual,triangle(v,(0,1,2),0,t))


def test_captured_polyhedron_35_real_gl():
    import pytest
    import shiboken6
    from unittest.mock import patch
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QImage
    from unit_cell_gui import Atom,AtomComponent,Polyhedron,Scene,UnitCellViewer
    app=QApplication.instance() or QApplication([])
    if app.platformName() in ('offscreen','minimal'):
        pytest.skip('OpenGL display required')
    data=next(p for p in cases() if p['index']==35)
    obj,v,vis,ns,N=geometry(data)
    v=v-v.mean(axis=0)
    component=AtomComponent('K:2','K2','K',1.,'#999999',.3)
    poly=Polyhedron(np.zeros(3),v,obj.faces,'K:2','K2',(component,))
    scene=Scene((Atom('K:2','K2',(component,)),),np.zeros((1,3)),np.empty((0,2),int),np.empty((0,3)),np.empty((0,2),int),np.eye(3),(poly,),4.)
    views=[];images=[]
    try:
        for backend in ('python','glsl'):
            with patch.dict('os.environ',{'UNIT_CELL_GUI_HATCH_BACKEND':backend}):
                view=UnitCellViewer();views.append(view);view.resize(640,480);view.set_scene(scene)
                view.set_display_options(engraving=True,show_polyhedra=True,show_atoms=False,show_cell=False,show_basis=False,hatch_density=22,hatch_grip=0)
                view.set_orientation(np.eye(3));view.show();app.processEvents()
                image=view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
                assert view.opengl_error is None and not image.isNull()
                images.append(np.frombuffer(image.bits(),np.uint8,count=image.sizeInBytes()).copy().reshape(image.height(),image.width(),4))
        assert views[1].hatch_gpu_error is None
        diff=np.abs(images[0].astype(np.int16)-images[1].astype(np.int16))[:,:,:3]
        assert diff.mean()<.1 and np.any(diff>10,axis=2).mean()<.005
        assert np.any(images[1][:,:,:3]<64)
    finally:
        for view in views:
            view.close();shiboken6.delete(view)
        app.processEvents()
