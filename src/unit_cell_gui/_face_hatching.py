"""Experimental view-dependent hatch construction (0.3.1a8).

Keep the 0.3.0 density and seed rules. Only seed polygons are split; dependent
faces inherit actual edge crossings. The visible-edge weight is the projected
length divided by its 3-D length, not a random probability.
"""
from __future__ import annotations

import numpy as np
from .hatching import (face_hatch_segments, propagated_hatch_directions,
                       quadrilateral_hatch_line_count, _transport_hatch_direction)


def enabled(polyhedron):
    # The octahedron has its own established rules; preserve them verbatim.
    faces = polyhedron.faces
    octahedron = (polyhedron.coordination_number == 6 and len(faces) == 8
                  and all(len(f) == 3 for f in faces))
    return not octahedron


def _unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-12 else None


def _clip(points, centre, direction, normal):
    across = _unit(np.cross(normal, direction))
    if across is None:
        return None
    values = (points - centre) @ across
    tol = max(1e-12, float(np.max(np.linalg.norm(points - points[0], axis=1))) * 1e-10)
    hits = []
    for i, a in enumerate(points):
        j = (i + 1) % len(points)
        x, y = values[i], values[j]
        if abs(x) <= tol:
            hits.append(a)
        if x * y < 0:
            hits.append(a + x / (x-y) * (points[j]-a))
    if len(hits) < 2:
        return None
    hits = np.asarray(hits)
    offsets = (hits-centre) @ direction
    first, last = hits[offsets.argmin()], hits[offsets.argmax()]
    return (first, last) if np.linalg.norm(last-first) > tol else None


def triangle(vertices, face, apex, fractions):
    a = vertices[apex]
    b, c = [vertices[j] for j in face if j != apex]
    return [(a+t*(b-a), a+t*(c-a)) for t in fractions]


def split_seed(vertices, face, apex, normal, divisions):
    """The near triangle gives N, the diagonal, and the physical spacing."""
    k = face.index(apex)
    cycle = face[k:] + face[:k]
    a, b, e = vertices[[cycle[0], cycle[1], cycle[-1]]]
    # The initial virtual triangle is the same construction as a real one.
    # Install its N strokes and its separate diagonal before any pitch checks.
    result = triangle(vertices, (cycle[0],cycle[1],cycle[-1]), apex,
                      np.arange(1, divisions+1,dtype=float)/(divisions+1))
    result.append((b,e))
    direction = _unit(e-b)
    if direction is None:
        return result  # No well-defined diagonal direction; keep the fan.
    across = _unit(np.cross(normal, direction))
    if across is None:
        return result
    if (a-b) @ across > 0:
        across = -across
    h = float(-(a-b) @ across) / (divisions+1)
    remainder = vertices[list(cycle[1:])]
    width = float(np.max((remainder-b) @ across))
    if width <= 1e-12:
        return result
    theta = 0.
    if len(face) == 5:
        target = _unit(remainder[2]-remainder[1])
        if target is not None:
            if target @ direction < 0:
                target = -target
            theta = float(np.arctan2(normal @ np.cross(direction,target), direction @ target))
    # A pathological near-flat seed cannot supply a usable physical pitch.
    # Keep its N strokes and diagonal; use N interior strokes in the remainder, not thousands. Ordinary splits are unchanged.
    if h <= 1e-12 or width / h > 4096:
        h = width / (divisions + 1)
    for k in range(1, int(np.ceil(width/h-1e-10))):
        segment = _clip(remainder, b+k*h*across, direction, normal)
        if segment is None:
            continue
        if len(face) == 5:
            centre = (segment[0]+segment[1])/2
            alpha = theta*k*h/width
            dr = direction*np.cos(alpha)+np.cross(normal,direction)*np.sin(alpha)
            segment = _clip(remainder, centre, dr, normal)
        if segment is not None:
            result.append(segment)
    return result


def edge_weight(a, b):
    delta = b-a
    length = float(np.linalg.norm(delta))
    return float(np.linalg.norm(delta[:2])/length) if length > 1e-12 else 0.


def edge_marks(segments, a, b):
    edge = b-a
    den = float(edge @ edge)
    if den <= 1e-24:
        return np.empty(0)
    points = np.asarray(segments, dtype=float).reshape(-1,3)
    t = (points-a) @ edge / den
    tol = max(1e-9, np.sqrt(den)*1e-7)
    mask = ((t > 1e-7) & (t < 1-1e-7) &
            (np.linalg.norm(points-a-t[:,None]*edge, axis=1) < tol))
    return np.unique(np.round(t[mask], 12))


def edge_loss(a,b):
    """Ordered endpoint mismatch: unmatched endpoint costs one interval."""
    if len(a)==len(b) and np.allclose(a,b,rtol=0,atol=1e-9):
        return 0.
    if not len(a) or not len(b):
        return float(len(a)+len(b))
    spacing = 1/(max(len(a),len(b))+1)
    previous = np.arange(len(b)+1, dtype=float)
    for i,x in enumerate(a,1):
        current = np.empty_like(previous);current[0]=i
        for j,y in enumerate(b,1):
            current[j]=min(previous[j]+1,current[j-1]+1,previous[j-1]+abs(x-y)/spacing)
        previous=current
    return float(previous[-1])


def _direction(segments, fallback, edge=None, vertices=None):
    if not segments:
        return fallback
    if edge is not None:
        a,b = vertices[list(edge)]
        # Prefer strokes that actually reach the shared edge, nearest its midpoint.
        choices=[]
        for seg in segments:
            marks=edge_marks([seg],a,b)
            if len(marks): choices.append((abs(float(marks[0])-.5),seg))
        if choices:
            seg=min(choices,key=lambda p:p[0])[1]
            d=_unit(seg[1]-seg[0])
            if d is not None:return d
    d=_unit(segments[0][1]-segments[0][0])
    return d if d is not None else fallback


def _triangle_dependent(vertices,face,neighbors,direction,divisions,*,all_sides=True):
    # All three real sides are candidates. Edge agreement is primary;
    # transported direction only breaks ties (including no known neighbours).
    def angular(apex):
        b,c=[vertices[i] for i in face if i!=apex]
        d=_unit(c-b)
        return abs(float(d@direction)) if d is not None else -1.
    options=[]
    apices=sorted(face,key=lambda a:(-round(angular(a),12),a))
    if not all_sides:
        apices=apices[:1]
    else:
        # If both neighbours have incoming marks, prefer directions that can
        # connect both edges. A third marked edge would be incompatible.
        marked=[edge for edge,_,marks,_ in neighbors if len(marks)]
        compatible=[a for a in apices if all(a in edge for edge in marked)]
        if compatible:
            apices=compatible
    for apex in apices:
        fractions=[np.arange(1,divisions+1)/(divisions+1)]
        for edge,w,marks,_ in neighbors:
            if apex in edge and len(marks):
                fractions.append(marks if apex==edge[0] else 1-marks[::-1])
        for t in fractions:
            options.append(triangle(vertices,face,apex,t))
    def cost(segments):
        return sum(w*edge_loss(edge_marks(segments,*vertices[list(edge)]), marks)
                   for edge,w,marks,_ in neighbors)
    return min(options,key=lambda s:round(cost(s),9))


def _polygon_dependent(vertices,face,normal,direction,parent,parent_step):
    edge,weight,marks,_=parent
    points=vertices[list(face)];a,b=vertices[list(edge)]
    across=_unit(np.cross(normal,direction))
    if across is None:return None
    origin=points[0];values=(points-origin)@across
    low,high=float(values.min()),float(values.max())
    if high-low<=1e-12:return []
    levels=np.sort((a+marks[:,None]*(b-a)-origin)@across)
    if len(levels)>=2 and float(np.ptp(levels))>1e-12:
        step=float(np.median(np.diff(levels)))
    elif parent_step is not None:
        step=parent_step
        if not len(levels):
            # A parent whose strokes run along the common edge has no incoming
            # endpoints. Use that edge as the phase origin, not a local apex.
            levels=np.array([float((a-origin)@across)])
    else:
        return None
    if step<=1e-12 or (high-low)/step>4096:return None
    # Keep inherited endpoints exactly and extend the same phase on either side.
    first,last=float(levels[0]),float(levels[-1])
    before=first-step*np.arange(1,int(np.ceil(max(0.,first-low)/step)))
    after=last+step*np.arange(1,int(np.ceil(max(0.,high-last)/step)))
    levels=np.sort(np.r_[before,levels,after]);out=[]
    for x in levels:
        if low+1e-10<x<high-1e-10:
            seg=_clip(points,origin+x*across,direction,normal)
            if seg is not None:out.append(seg)
    return out


def _face_segments(polyhedron,vertices,visible,normals,divisions):
    """Compute shared CPU/GPU geometry. Preserve seed triangles and front rules."""
    faces=tuple(tuple(f) for f in polyhedron.faces)
    visible=tuple(visible)
    if not visible:return {}
    anchor=max(visible,key=lambda i:float(normals[i][2]))
    blank={anchor} if float(normals[anchor][2])>=.999 else set()
    directions=propagated_hatch_directions(faces,vertices,visible,blank)
    depths={i:float(vertices[list(faces[i]),2].mean()) for i in visible}
    # Restore the numerical depth tolerance of 0.3.0/a3. The global vertex
    # is the reference, not the centroid or a transported hatch direction.
    # Only numerical depth ties are included; this is not a near-edge mode.
    visible_vertices = sorted({j for i in visible for j in faces[i]})
    nearest = max(visible_vertices, key=lambda j: float(vertices[j, 2]))
    near_depth = float(vertices[nearest, 2])
    depth_tol = max(1e-12, float(np.ptp(vertices[:, 2])) * 1e-9)
    near_vertices = {j for j in visible_vertices
                     if near_depth - float(vertices[j, 2]) <= depth_tol}
    edges={}
    for i in visible:
        f=faces[i]
        for a,b in zip(f,f[1:]+f[:1]):
            edges.setdefault(tuple(sorted((a,b))),[]).append(i)
    adjacency={i:[] for i in visible}
    for e,owners in edges.items():
        for i in owners:
            adjacency[i].extend((e,j) for j in owners if j!=i)
    result={i:[] for i in blank}; seeds=set(blank)
    def legacy(i):
        count=quadrilateral_hatch_line_count(divisions) if len(faces[i])==4 else divisions
        return face_hatch_segments(vertices[list(faces[i])],directions[i],count)
    # Establish the whole vertex fan before any dependent face is evaluated.
    # The frontal anchor itself stays blank. For all other visible faces the
    # nearest-vertex fan takes precedence over adjacency to that blank face.
    fractions = np.arange(1, divisions+1, dtype=float)/(divisions+1)
    for i in visible:
        if i in blank:
            continue
        f = faces[i]
        if not near_vertices.intersection(f):
            if any(j in blank for _,j in adjacency[i]):
                result[i] = legacy(i)
                seeds.add(i)
            continue
        apex = nearest if nearest in f else max(f, key=lambda j: float(vertices[j, 2]))
        if len(f) == 3:
            # Every triangle in the nearest fan is independent and has exactly N
            # strokes at the same fractions. No inheritance or physical pitch.
            result[i] = triangle(vertices, f, apex, fractions)
        elif len(f) in (4,5):
            # Never replace the virtual initial triangle by a full-face hatch.
            result[i] = split_seed(vertices, f, apex, normals[i], divisions)
        else:
            result[i] = legacy(i)
        seeds.add(i)
    dependent_triangles = []
    for i in sorted(visible,key=lambda i:(-depths[i],i)):
        if i in seeds:continue
        f=faces[i];ns=[]
        for edge,j in adjacency[i]:
            if j in result and j not in blank:
                a,b=vertices[list(edge)]
                ns.append((edge,edge_weight(a,b),edge_marks(result[j],a,b),j))
        ns.sort(key=lambda t:(-t[1],-depths[t[3]],t[3],t[0]))
        direction=directions[i]
        parent_step=None
        if ns:
            edge,_,_,j=ns[0]
            parent_dir=_direction(result[j],directions[j],edge,vertices)
            direction=_transport_hatch_direction(parent_dir,vertices[edge[1]]-vertices[edge[0]],normals[j],normals[i])
            if len(result[j])>=2:
                axis=_unit(np.cross(normals[j],parent_dir))
                if axis is not None:
                    centres=np.asarray(result[j]).mean(axis=1)
                    steps=np.diff(np.sort(centres@axis))
                    steps=steps[steps>1e-12]
                    if len(steps):parent_step=float(np.median(steps))
        if len(f)==3:
            result[i]=_triangle_dependent(vertices,f,ns,direction,divisions,all_sides=False)
            dependent_triangles.append((i,direction))
        elif ns and len(f) in (4,5):
            s=_polygon_dependent(vertices,f,normals[i],direction,ns[0],parent_step)
            result[i]=legacy(i) if s is None else s
        else:
            result[i]=legacy(i)
    # A later neighbour may complete a previously incomplete boundary.
    # Refine only dependent triangles, keeping all seeds and polygons intact.
    for i,direction in dependent_triangles:
        ns=[]
        for edge,j in adjacency[i]:
            if j in result and j not in blank:
                a,b=vertices[list(edge)]
                ns.append((edge,edge_weight(a,b),edge_marks(result[j],a,b),j))
        ns.sort(key=lambda t:(-t[1],-depths[t[3]],t[3],t[0]))
        candidate=_triangle_dependent(vertices,faces[i],ns,direction,divisions)
        def cost(strokes):
            return sum(w*edge_loss(edge_marks(strokes,*vertices[list(e)]),m)
                       for e,w,m,_ in ns)
        if round(cost(candidate),9)<round(cost(result[i]),9):
            result[i]=candidate
    return result


# Absolute tolerance in angstroms, as in the diagnostic replay. Geometry is
# private to hatching; original face IDs are retained for rendering and lift.
HATCH_VERTEX_TOLERANCE = 0.01


def _normalize_hatch_geometry(polyhedron, vertices, visible, normals):
    from types import SimpleNamespace
    v=np.asarray(vertices,dtype=float)
    world=np.asarray(getattr(polyhedron,'vertices',v),dtype=float)
    groups=[]
    delta=world[:,None,:]-world[None,:,:]
    close=np.einsum("ijk,ijk->ij",delta,delta)<HATCH_VERTEX_TOLERANCE**2
    if not np.any(np.triu(close,k=1)):
        return polyhedron,v,tuple(visible),normals,None
    # Complete-link grouping prevents a chain of short distances from merging
    # two vertices farther apart than the stated tolerance.
    for i in range(len(v)):
        for group in groups:
            if np.all(close[i,group]):
                group.append(i)
                break
        else:
            groups.append([i])
    if len(groups)==len(v):
        return polyhedron,v,tuple(visible),normals,None
    index={j:i for i,g in enumerate(groups) for j in g}
    merged=np.array([v[g].mean(axis=0) for g in groups])
    faces=[]; original=[]; ns={}; vis=[]; seen=set()
    visible=set(visible)
    for i,f in enumerate(polyhedron.faces):
        ff=tuple(dict.fromkeys(index[j] for j in f))
        key=frozenset(ff)
        if len(ff)<3 or key in seen:
            continue
        q=merged[list(ff)]; q=q-q.mean(axis=0)
        n=_unit(np.cross(q,np.roll(q,-1,axis=0)).sum(axis=0))
        if n is None:
            continue
        if i not in normals:
            continue
        if n@normals[i]<0:
            n=-n
        j=len(faces);faces.append(ff);original.append(i);ns[j]=n;seen.add(key)
        # Do not hatch a face that the renderer has culled.
        if i in visible and n[2]>1e-9:
            vis.append(j)
    return SimpleNamespace(faces=tuple(faces),coordination_number=len(merged)),merged,vis,ns,original


def face_segments(polyhedron,vertices,visible,normals,divisions):
    """Shared hatching geometry; leave original mesh and atomic sites intact."""
    visible=tuple(visible)
    p,v,vis,ns,original=_normalize_hatch_geometry(polyhedron,vertices,visible,normals)
    result=_face_segments(p,v,vis,ns,divisions)
    if original is None:
        return result
    out={i:[] for i in visible}
    for i,strokes in result.items():
        out[original[i]]=strokes
    return out
