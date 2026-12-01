"""K2O13 regression geometry and reconstructed control rotations."""
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from unit_cell_gui._face_hatching import face_segments, split_seed, edge_marks, edge_weight, enabled
from unit_cell_gui._gpu_hatching import pack_plans
VERTICES = np.array([[-1.46960457, 1.47136563, -1.989], [-1.46960457, 1.47136563, 1.989], [2.170758030000001, -0.2255414699999997, -1.989], [2.170758030000001, -0.2255414699999997, 1.989], [0.22478672999999996, -2.1715127700000005, -1.989], [0.22478672999999996, -2.1715127700000005, 1.989], [2.17578963, -2.17654437, 0.0], [-0.46076877, 3.1519200299999994, 0.0], [-3.1526747700000004, 0.46001403000000024, 0.0], [1.3292229299999998, 2.32799553, -1.989], [1.3292229299999998, 2.32799553, 1.989], [-2.32875027, -1.32997767, -1.989], [-2.32875027, -1.32997767, 1.989]])
FACES = ((7, 0, 8), (8, 0, 11), (8, 1, 7), (9, 0, 7), (12, 1, 8), (12, 8, 11), (7, 1, 10), (9, 7, 10), (4, 2, 6), (5, 4, 6), (6, 2, 3), (6, 3, 5), (4, 11, 0, 9, 2), (12, 11, 4, 5), (10, 3, 2, 9), (3, 10, 1, 12, 5))

ROTATIONS = np.array([[[-0.5405440602835412, 0.48439368823311135, -0.6878770774579617], [0.8310175338055162, 0.4349491313777995, -0.346740697959578], [0.13123253178987648, -0.7590665372110807, -0.6376488176781936]], [[-0.4348659500412475, 0.11898368837810619, -0.8925998472970207], [0.8306819530043303, 0.43568291290683403, -0.34662356000988676], [0.3476479518818351, -0.892201368134435, -0.2883012664755523]], [[-0.48498100818818096, 0.5392872265950467, 0.6884494962800088], [0.08150173941917702, -0.7559289504714307, 0.6495605347546982], [0.8707186044689891, 0.3711343544736645, 0.32265833750422784]]])
POLY=SimpleNamespace(faces=FACES,coordination_number=13)
def geometry(r):
    v=VERTICES@r.T;ns={}
    for i,f in enumerate(FACES):
        a,b,c=v[list(f[:3])];n=np.cross(b-a,c-a);ns[i]=n/np.linalg.norm(n)
    return v,[i for i,n in ns.items() if n[2]>1e-9],ns

def same_marks(s,t,v,e):
    a,b=v[list(e)];np.testing.assert_allclose(edge_marks(s,a,b),edge_marks(t,a,b),atol=1e-10)

def test_control_views():
    expected=({12:25,13:17,1:16},{13:12,12:14,14:12},{14:17,15:22,10:8})
    for k,r in enumerate(ROTATIONS):
        v,vis,ns=geometry(r);h=face_segments(POLY,v,vis,ns,8)
        for i,n in expected[k].items():assert len(h[i])==n,(k,i)
        near=int(v[:,2].argmax())
        for i in vis:
            if near in FACES[i] and len(FACES[i])==3:
                assert len(h[i])==8
                b,c=[v[j] for j in FACES[i] if j!=near]
                np.testing.assert_allclose(np.cross(np.diff(np.asarray(h[i]),axis=1)[:,0],c-b),0,atol=1e-10)

def test_right_triangle_weighted_parent():
    v,vis,ns=geometry(ROTATIONS[0]);h=face_segments(POLY,v,vis,ns,8)
    same_marks(h[1],h[12],v,(0,11))
    assert edge_weight(v[0],v[11])>edge_weight(v[8],v[11])
    np.testing.assert_allclose(np.cross(np.diff(np.asarray(h[1]),axis=1)[:,0],v[0]-v[8]),0,atol=1e-10)
    assert len(edge_marks(h[5],v[8],v[11]))==8

def test_large_triangle_both_edges():
    v,vis,ns=geometry(ROTATIONS[2]);h=face_segments(POLY,v,vis,ns,8)
    same_marks(h[10],h[14],v,(3,2));same_marks(h[10],h[11],v,(3,6))
    np.testing.assert_allclose(np.cross(np.diff(np.asarray(h[10]),axis=1)[:,0],v[2]-v[6]),0,atol=1e-10)

def test_split_asymmetric_quad_preserves_step():
    v=np.array([[0,0,1.],[1,1,0.],[0,4,-3.],[-1,1,0.]])
    n=np.cross(v[1]-v[0],v[2]-v[0]);n/=np.linalg.norm(n)
    h=split_seed(v,(0,1,2,3),0,n,4)
    assert len(h)==19
    np.testing.assert_allclose(h[4],[v[1],v[3]])
    np.testing.assert_allclose(np.diff(np.asarray(h).mean(axis=1)[:,1]),.2)

def test_roll_invariance():
    for r in ROTATIONS:
        v,vis,ns=geometry(r);h=face_segments(POLY,v,vis,ns,8)
        for a in (.37,1.2,2.1):
            c,s=np.cos(a),np.sin(a);roll=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            vv,vis2,nn=geometry(roll@r);other=face_segments(POLY,vv,vis2,nn,8)
            assert set(h)==set(other)
            for i in h:
                assert len(h[i])==len(other[i]),i
                np.testing.assert_allclose(np.asarray(h[i])@roll.T,np.asarray(other[i]),atol=1e-9)

def test_explicit_gpu_pack_uses_same_endpoints():
    v,vis,ns=geometry(ROTATIONS[0]);h=face_segments(POLY,v,vis,ns,8)
    records,faces,max_lines=pack_plans(POLY,v,[],vis,ns,8,.001)
    items=[(i,s) for i,s in h.items() if s]
    assert faces==len(items);assert max_lines==max(len(s) for _,s in items)
    for k,(i,s) in enumerate(items):
        start,n,count,_=records[3*k];assert records[3*k+1,2]==2
        assert int(count)==len(s);assert int(n)==2*len(s)
        np.testing.assert_allclose(records[int(start):int(start+n),:3],np.asarray(s).reshape(-1,3)+ns[i]*.001,atol=2e-7)

def test_legacy_switch_no_longer_selects_old_algorithm():
    from unit_cell_gui._gpu_hatching import face_plans
    from unit_cell_gui.view_helpers import _polyhedron_hatches
    import pytest
    v,vis,ns=geometry(ROTATIONS[0]);h=face_segments(POLY,v,vis,ns,8)
    for mode in ('legacy','experimental','unknown'):
        with patch.dict('os.environ',{'UNIT_CELL_GUI_PENTAGON_HATCHING':mode}):
            assert enabled(POLY)
            actual=_polyhedron_hatches(POLY,v,[],vis,ns,8,lambda x:x)
            for i in vis:
                np.testing.assert_allclose(actual[i], h[i], rtol=0, atol=1e-12)
            records,faces,max_lines=pack_plans(POLY,v,[],vis,ns,8,.001)
            assert faces==sum(bool(s) for s in h.values())
            assert max_lines==max(map(len,h.values()))
            assert np.all(records[1:3*faces:3,2]==2)
            with pytest.raises(ValueError,match='explicit face segments'):
                face_plans(POLY,v,[],vis,ns,8)
            octa=SimpleNamespace(faces=((0,1,2),)*8,coordination_number=6)
            assert not enabled(octa)

def test_real_gl_explicit_strokes():
    import pytest
    import shiboken6
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QImage
    from unit_cell_gui import Atom, AtomComponent, Polyhedron, Scene, UnitCellViewer
    app=QApplication.instance() or QApplication([])
    if app.platformName() in ('offscreen','minimal'):
        pytest.skip('OpenGL display required')
    component=AtomComponent('K:2','K2','K',1.,'#999999',.3)
    poly=Polyhedron(np.zeros(3),VERTICES,FACES,'K:2','K2',(component,))
    scene=Scene((Atom('K:2','K2',(component,)),),np.zeros((1,3)),np.empty((0,2),int),np.empty((0,3)),np.empty((0,2),int),np.eye(3),(poly,),4.)
    viewers=[]
    try:
        for backend in ('python','glsl'):
            with patch.dict('os.environ',{'UNIT_CELL_GUI_HATCH_BACKEND':backend}):
                viewer=UnitCellViewer();viewers.append(viewer);viewer.resize(640,480);viewer.set_scene(scene)
                viewer.set_display_options(engraving=True,show_polyhedra=True,show_atoms=False,show_cell=False,show_basis=False,hatch_density=22,hatch_grip=0)
                viewer.show();app.processEvents()
        for rotation in ROTATIONS:
            images=[]
            for viewer in viewers:
                viewer.set_orientation(rotation)
                image=viewer.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
                assert viewer.opengl_error is None
                assert not image.isNull()
                images.append(np.frombuffer(image.bits(),np.uint8,count=image.sizeInBytes()).copy().reshape(image.height(),image.width(),4))
            assert viewers[1]._hatch_gpu_program
            assert viewers[1].hatch_gpu_error is None
            assert all(b.texture for b in viewers[1]._hatch_buffers.values())
            diff=np.abs(images[0].astype(np.int16)-images[1].astype(np.int16))[:,:,:3]
            assert diff.mean()<.1
            assert np.any(diff>10,axis=2).mean()<.005
        ta3=Polyhedron(np.zeros(3),TA3_VERTICES,TA3_FACES,'K:2','K2',(component,))
        scene=Scene((Atom('K:2','K2',(component,)),),np.zeros((1,3)),np.empty((0,2),int),np.empty((0,3)),np.empty((0,2),int),np.eye(3),(ta3,),4.)
        images=[]
        for viewer in viewers:
            viewer.set_scene(scene);viewer.set_orientation(np.eye(3));app.processEvents()
            image=viewer.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
            assert viewer.opengl_error is None and not image.isNull()
            images.append(np.frombuffer(image.bits(),np.uint8,count=image.sizeInBytes()).copy().reshape(image.height(),image.width(),4))
        assert viewers[1].hatch_gpu_error is None
        diff=np.abs(images[0].astype(np.int16)-images[1].astype(np.int16))[:,:,:3]
        assert diff.mean()<.1
        assert np.any(diff>10,axis=2).mean()<.005
    finally:
        for viewer in viewers:
            viewer.close();shiboken6.delete(viewer)
        app.processEvents()

# Ta3--O hull reconstructed from the supplied CIF and screenshot.
# Approximate orientation only, not the original application scene.
TA3_VERTICES = np.array([[0.5156438079085073, -1.9793156100629343, 0.5792965887240382], [-1.8347100247712436, 0.97086826882482, 0.7788553505871431], [1.2832516260205562, 1.1459228187571313, -1.3983876019589607], [2.3489039148178446, 0.085297535089601, 0.9522423945525708], [0.2804731746459248, -1.3543837611161762, -2.125645848783614], [0.08328224800417694, -0.041903317781776174, 2.5343044465194833], [-1.985148492167743, -1.4815846139875533, -0.5435837968167013], [0.6418183870577556, 2.22039478223938, 1.100762604930353], [-1.4266123531141643, 0.780713486033603, -1.9771256384058318], [0.6447323699089637, 2.220558384622495, 1.0987277984326456], [-1.4236983702629562, 0.7808770884167179, -1.9791604449035392]])
TA3_FACES = ((3, 0, 4), (4, 0, 6), (5, 0, 3), (6, 0, 5), (5, 1, 6), (4, 2, 3), (10, 9, 2), (2, 9, 3), (10, 2, 4), (7, 1, 5), (1, 8, 6), (7, 8, 1), (3, 9, 7, 5), (6, 8, 10, 4), (10, 8, 7, 9))
TA3=SimpleNamespace(faces=TA3_FACES,coordination_number=len(TA3_VERTICES))

def assert_global_fan(poly,v,vis,ns,divisions):
    h=face_segments(poly,v,vis,ns,divisions)
    # The TA3 fixture intentionally contains two close pairs. Test the fan
    # against their independently calculated means, not the unmerged vertices.
    from unit_cell_gui._face_hatching import _normalize_hatch_geometry
    normalized,vv,vis2,ns2,original=_normalize_hatch_geometry(poly,v,vis,ns)
    if poly is TA3:
        np.testing.assert_allclose(vv,np.vstack((v[:7],(v[7]+v[9])/2,(v[8]+v[10])/2)),atol=1e-12)
    if original is not None:
        h={i:h[original[i]] for i in vis2}
        poly,v,vis,ns=normalized,vv,vis2,ns2
    near=max({j for i in vis for j in poly.faces[i]},key=lambda j:v[j,2])
    fractions=np.arange(1,divisions+1)/(divisions+1)
    for i in vis:
        f=poly.faces[i]
        if near not in f:continue
        k=f.index(near);a=v[near];b,c=v[f[(k+1)%len(f)]],v[f[k-1]]
        expected=np.array([(a+t*(b-a),a+t*(c-a)) for t in fractions])
        actual=np.asarray(h[i][:divisions])
        if np.linalg.norm(actual[0,0]-expected[0,0])>np.linalg.norm(actual[0,1]-expected[0,0]):
            actual=actual[:,::-1]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
        if len(f) in (4,5):np.testing.assert_allclose(h[i][divisions],[b,c],atol=1e-10)
    return h

def test_global_fan_is_not_a_legacy_direction_guess():
    # Wrong transported directions must not affect any initial triangle.
    v=TA3_VERTICES.copy();ns={}
    for i,f in enumerate(TA3_FACES):
        a,b,c=v[list(f[:3])];n=np.cross(b-a,c-a);ns[i]=n/np.linalg.norm(n)
    vis=[i for i in ns if ns[i][2]>1e-9]
    assert max(ns[i][2] for i in vis)<.999
    with patch('unit_cell_gui._face_hatching.propagated_hatch_directions',return_value={i:np.array([1.,0.,0.]) for i in vis}):
        assert_global_fan(TA3,v,vis,ns,12)

def test_global_fan_random_views():
    rng=np.random.default_rng(42)
    for poly,vertices in ((POLY,VERTICES),(TA3,TA3_VERTICES)):
        for _ in range(64):
            r,_=np.linalg.qr(rng.normal(size=(3,3)));r[0]*=np.linalg.det(r)
            v=vertices@r.T;ns={}
            for i,f in enumerate(poly.faces):
                a,b,c=v[list(f[:3])];n=np.cross(b-a,c-a);ns[i]=n/np.linalg.norm(n)
            vis=[i for i in ns if ns[i][2]>1e-9]
            if max(ns[i][2] for i in vis)>=.999:continue
            assert_global_fan(poly,v,vis,ns,8)


def test_five_equal_triangles_at_nearest_vertex():
    angles = np.arange(5) * 2*np.pi/5
    vertices = np.vstack(([0.,0.,2.], np.column_stack((np.cos(angles),np.sin(angles),np.zeros(5)))))
    faces = tuple((0, i+1, (i+1)%5+1) for i in range(5))
    poly = SimpleNamespace(faces=faces,coordination_number=6)
    normals = {}
    for i,(a,b,c) in enumerate(faces):
        n = np.cross(vertices[b]-vertices[a], vertices[c]-vertices[a])
        normals[i] = n / np.linalg.norm(n)
    with patch('unit_cell_gui._face_hatching._triangle_dependent',side_effect=AssertionError('initial triangle must not inherit')):
        for divisions in (4,8,17,26):
            h=face_segments(poly,vertices,range(5),normals,divisions)
            t=np.arange(1,divisions+1)/(divisions+1)
            for i,(a,b,c) in enumerate(faces):
                assert len(h[i])==divisions
                np.testing.assert_allclose(h[i],[(vertices[a]+x*(vertices[b]-vertices[a]),vertices[a]+x*(vertices[c]-vertices[a])) for x in t])
                np.testing.assert_allclose(edge_marks(h[i],vertices[a],vertices[c]),edge_marks(h[(i+1)%5],vertices[a],vertices[c]),atol=1e-10)


def test_numerically_tied_nearest_vertices_do_not_inherit():
    # Two distinct mesh indices at the same camera depth to numerical precision.
    angles=np.arange(5)*2*np.pi/5
    v=np.vstack(([0.,0.,2.],np.column_stack((np.cos(angles),np.sin(angles),np.zeros(5))),[0.,0.,2.-1e-10]))
    f=tuple((0 if i<2 else 6,i+1,(i+1)%5+1) for i in range(5))
    p=SimpleNamespace(faces=f,coordination_number=7)
    ns={}
    for i,(a,b,c) in enumerate(f):
        n=np.cross(v[b]-v[a],v[c]-v[a]);ns[i]=n/np.linalg.norm(n)
    with patch('unit_cell_gui._face_hatching._triangle_dependent',side_effect=AssertionError('numerical depth tie is a seed')):
        h=face_segments(p,v,range(5),ns,8)
    assert all(len(s)==8 for s in h.values())
    for i,(a,b,c) in enumerate(f):
        np.testing.assert_allclose(h[i],[(v[a]+t*(v[b]-v[a]),v[a]+t*(v[c]-v[a])) for t in np.arange(1,9)/9])


def test_pathological_split_preserves_fan_without_generating_4095_strokes():
    # Planar convex quad with a nearly flat triangle at its nearest vertex.
    v=np.array([[0.,0.,1e-6],[1.,0.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    n=np.array([0.,-1.,0.])
    h=split_seed(v,(0,1,2,3),0,n,8)
    assert len(h)==17
    np.testing.assert_allclose(h[:8],[(v[0]+t*(v[1]-v[0]),v[0]+t*(v[3]-v[0])) for t in np.arange(1,9)/9])
    np.testing.assert_allclose(h[8],[v[1],v[3]])
    # The ordinary asymmetric quad remains covered by test_split_asymmetric_quad_preserves_step.


def test_virtual_and_real_fan_have_same_fractions_even_next_to_blank_face():
    # The frontal anchor is an intentional exception, but must not overwrite
    # the fan on an adjacent nonblank face. Use mixed 3/4/5-gons with a single
    # nearest vertex and deliberately irrelevant transported directions.
    a=np.array([0.,0.,2.]); angles=np.arange(4)*np.pi/2
    rim=np.column_stack((np.cos(angles),np.sin(angles),np.ones(4)))
    # Coplanar extensions of the two triangular sectors, away from a.
    v=np.vstack((a,rim,1.5*(rim[0]+rim[1])-2*a,
                 1.6*rim[1]+.3*rim[2]-.9*a,
                 .3*rim[1]+1.6*rim[2]-.9*a))
    f=((0,1,5,2),(0,2,6,7,3),(0,3,4),(0,4,1))
    p=SimpleNamespace(faces=f,coordination_number=len(v))
    ns={}
    for i,face in enumerate(f):
        n=np.cross(v[face[1]]-v[0],v[face[-1]]-v[0]);ns[i]=n/np.linalg.norm(n)
    for n in (4,8,17):
        with patch('unit_cell_gui._face_hatching.propagated_hatch_directions',return_value={i:np.array([1.,0.,0.]) for i in range(4)}):
            h=assert_global_fan(p,v,range(4),ns,n)
        for i,j,edge in ((0,1,(0,2)),(1,2,(0,3)),(2,3,(0,4)),(3,0,(0,1))):
            same_marks(h[i],h[j],v,edge)
    # Force the frontal exception on one face to exercise branch precedence.
    # This is a branch test, not a physical camera orientation.
    ns[3]=np.array([0.,0.,1.])
    with patch('unit_cell_gui._face_hatching.propagated_hatch_directions',return_value={i:np.array([1.,0.,0.]) for i in range(4)}):
        h=face_segments(p,v,range(4),ns,8)
    assert h[3]==[]
    for i in (0,1,2):
        b,c=v[f[i][1]],v[f[i][-1]]
        expected=[(a+t*(b-a),a+t*(c-a)) for t in np.arange(1,9)/9]
        np.testing.assert_allclose(h[i][:8],expected,atol=1e-10)
        if i<2:np.testing.assert_allclose(h[i][8],[b,c],atol=1e-10)
    same_marks(h[0],h[1],v,(0,2));same_marks(h[1],h[2],v,(0,3))


def test_virtual_triangle_preserved_when_pitch_is_below_numerical_tolerance():
    v=np.array([[0.,0.,1e-13],[1.,0.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    n=np.array([0.,-1.,0.])
    h=split_seed(v,(0,1,2,3),0,n,8)
    assert len(h)==17
    np.testing.assert_allclose(h[:8],[(v[0]+t*(v[1]-v[0]),v[0]+t*(v[3]-v[0])) for t in np.arange(1,9)/9],rtol=0,atol=1e-15)
    np.testing.assert_allclose(h[8],[v[1],v[3]])


def test_pentagon_from_reported_a6_view_never_uses_legacy_mode():
    # Approximate orthographic reconstruction of the user-reported view.
    r=np.array([[-0.6316126550282434,-0.6913718946358227,-0.350813849948725],
                [-0.3680109671569795,0.6656326134290954,-0.649231200722622],
                [0.6823733450687814,-0.2809592982038958,-0.6748544218514215]])
    from unit_cell_gui.view_helpers import _polyhedron_hatches
    v,vis,ns=geometry(r)
    assert int(np.argmax(v[:,2]))==2
    expected=face_segments(POLY,v,vis,ns,11)
    assert len(expected[12])==34
    np.testing.assert_allclose(expected[12][11],v[[4,9]],atol=1e-10)
    with patch.dict('os.environ',{'UNIT_CELL_GUI_PENTAGON_HATCHING':'legacy'}):
        actual=_polyhedron_hatches(POLY,v,[],vis,ns,11,lambda x:x)
        np.testing.assert_allclose(actual[12], expected[12], rtol=0, atol=1e-12)
        records,faces,max_lines=pack_plans(POLY,v,[],vis,ns,11,.001)
        index=[i for i,s in expected.items() if s].index(12)
        start,n,count,_=records[3*index]
        assert int(count)==34 and int(n)==68 and records[3*index+1,2]==2
        np.testing.assert_allclose(records[int(start):int(start+n),:3],np.asarray(expected[12]).reshape(-1,3)+ns[12]*.001,atol=2e-7)
