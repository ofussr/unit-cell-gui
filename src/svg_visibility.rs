//! Visibility of filled vector primitives under orthographic projection.
use crate::{
    Bounds, P2, P3, Primitive, clip_faces, overlaps, plane_value, primitive, read_f64,
    spatial::SpatialIndex,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::f64::consts::PI;

const XY_EPS: f64 = 1e-8;
const Z_EPS: f64 = 1e-7;
type Polygon2 = Vec<P2>;
type Polygon3 = Vec<P3>;

fn face(points: Polygon3) -> Option<Primitive> {
    let (&origin, rest) = points.split_first()?;
    let normal = rest.windows(2).find_map(|pair| {
        let a: P3 = std::array::from_fn(|i| pair[0][i] - origin[i]);
        let b: P3 = std::array::from_fn(|i| pair[1][i] - origin[i]);
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        (cross[2].abs() > XY_EPS).then_some(cross)
    })?;
    Some(primitive(points, normal, false, 0.0, XY_EPS))
}

fn area(points: &[P2]) -> f64 {
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(p, q)| p[0] * q[1] - p[1] * q[0])
        .sum::<f64>()
        .abs()
        * 0.5
}

fn halfspace<const N: usize>(
    polygon: &[[f64; N]],
    value: impl Fn([f64; N]) -> f64,
) -> Vec<[f64; N]> {
    let Some(&last) = polygon.last() else {
        return Vec::new();
    };
    let mut previous = last;
    let mut d0 = value(previous);
    let mut result = Vec::with_capacity(polygon.len() + 1);
    for &current in polygon {
        let d1 = value(current);
        if (d0 < 0.0) != (d1 < 0.0) {
            let t = d0 / (d0 - d1);
            result.push(std::array::from_fn(|i| {
                previous[i] + t * (current[i] - previous[i])
            }));
        }
        if d1 >= 0.0 {
            result.push(current);
        }
        previous = current;
        d0 = d1;
    }
    result
}

fn difference(polygon: &[P2], planes: &[P3], depth_test: P3) -> Option<Vec<Polygon2>> {
    let mut inside = halfspace(polygon, |p| plane_value(depth_test, p));
    if area(&inside) <= XY_EPS {
        return None;
    }
    let mut outside_parts = Vec::new();
    let behind = halfspace(polygon, |p| -plane_value(depth_test, p));
    if area(&behind) > XY_EPS {
        outside_parts.push(behind);
    }
    for &plane in planes {
        let outside = halfspace(&inside, |p| -plane_value(plane, p));
        if area(&outside) > XY_EPS {
            outside_parts.push(outside);
        }
        inside = halfspace(&inside, |p| plane_value(plane, p));
        if area(&inside) <= XY_EPS {
            // The removed intersection has no area.
            return None;
        }
    }
    Some(outside_parts)
}

struct Occluder {
    face: Primitive,
    owner: usize,
    atom: bool,
}

#[pyclass(module = "unit_cell_gui._ucg_native")]
pub struct SvgVisibility {
    opaque: Vec<Occluder>,
    index: SpatialIndex,
}

#[pymethods]
impl SvgVisibility {
    #[new]
    fn new(py: Python<'_>, objects: Vec<(bool, Vec<Polygon3>)>) -> Self {
        py.detach(|| {
            let mut opaque = Vec::new();
            for (owner, (atom, polygons)) in objects.into_iter().enumerate() {
                opaque.extend(polygons.into_iter().filter_map(face).map(|face| Occluder {
                    face,
                    owner,
                    atom,
                }));
            }
            let bounds = opaque.iter().map(|item| {
                let [left, top, right, bottom] = item.face.bounds;
                let top_z = item
                    .face
                    .points
                    .iter()
                    .map(|p| p[2])
                    .fold(f64::NEG_INFINITY, f64::max);
                ([left, top, f64::NEG_INFINITY], [right, bottom, top_z])
            });
            let index = SpatialIndex::from_boxes(bounds);
            Self { opaque, index }
        })
    }

    /// Return None for a wholly visible shape, or the remaining convex pieces.
    #[pyo3(signature = (polygons, owner=None, atom_limit=None))]
    fn clip(
        &mut self,
        py: Python<'_>,
        polygons: Vec<Polygon3>,
        owner: Option<usize>,
        atom_limit: Option<P3>,
    ) -> Option<Vec<Polygon2>> {
        py.detach(|| self.clip_polygons(polygons, owner, atom_limit))
    }

    /// Keep elliptic strokes as curves. Only their visibility masks are faceted.
    fn clip_arcs(
        &mut self,
        py: Python<'_>,
        arcs: &[u8],
        width: f64,
        depth_bias: f64,
    ) -> PyResult<Vec<Option<Vec<Polygon2>>>> {
        let arcs = read_f64(arcs)?;
        if arcs.len() % 11 != 0
            || arcs.iter().any(|x| !x.is_finite())
            || !width.is_finite()
            || width <= 0.
            || !depth_bias.is_finite()
        {
            return Err(PyValueError::new_err("invalid projected contact arcs"));
        }
        Ok(py.detach(|| {
            arcs.chunks_exact(11)
                .map(|arc| self.clip_polygons(arc_footprint(arc, width, depth_bias), None, None))
                .collect()
        }))
    }

    /// Clip to opaque objects before sorting, then reuse the visible mask
    /// for each fragment of a transparent polygon.
    fn order_translucent(
        &mut self,
        py: Python<'_>,
        polygons: Vec<(Polygon3, Option<P3>)>,
    ) -> Vec<(usize, Vec<Polygon2>)> {
        py.detach(|| {
            let mut layers = Vec::new();
            let mut masks = Vec::with_capacity(polygons.len());
            for (id, (points, atom_limit)) in polygons.into_iter().enumerate() {
                let Some(mut surface) = face(points) else {
                    masks.push(None);
                    continue;
                };
                let mask = self.clip_surfaces(std::iter::once(&surface), None, atom_limit);
                let mask = if let Some(regions) = mask {
                    if regions.is_empty() {
                        masks.push(None);
                        continue;
                    }
                    let mask = VisibleMask::new(regions);
                    if let Some(cropped) = mask.crop(&surface) {
                        surface = cropped;
                    }
                    Some(mask)
                } else {
                    None
                };
                layers.push(Layer { id, face: surface });
                masks.push(mask);
            }

            order_layers(layers)
                .into_iter()
                .filter_map(|layer| {
                    let regions = match &mut masks[layer.id] {
                        None => vec![projected_polygon(&layer.face)],
                        Some(mask) => mask.clip(&layer.face),
                    };
                    (!regions.is_empty()).then_some((layer.id, regions))
                })
                .collect()
        })
    }
}

impl SvgVisibility {
    fn clip_polygons(
        &mut self,
        polygons: Vec<Polygon3>,
        owner: Option<usize>,
        atom_limit: Option<P3>,
    ) -> Option<Vec<Polygon2>> {
        let surfaces = polygons.into_iter().filter_map(face).collect::<Vec<_>>();
        self.clip_surfaces(&surfaces, owner, atom_limit)
    }

    fn clip_surfaces<'a>(
        &mut self,
        surfaces: impl IntoIterator<Item = &'a Primitive>,
        owner: Option<usize>,
        atom_limit: Option<P3>,
    ) -> Option<Vec<Polygon2>> {
        let mut changed = false;
        let mut output = Vec::new();
        for subject in surfaces {
            let depth = subject.depth.unwrap();
            let [left, top, right, bottom] = subject.bounds;
            let back = subject
                .points
                .iter()
                .map(|p| {
                    atom_limit.map_or(p[2], |limit| p[2].min(plane_value(limit, [p[0], p[1]])))
                })
                .fold(f64::INFINITY, f64::min);
            let mut visible = vec![VisiblePiece::new(projected_polygon(subject))];
            let mut next = Vec::new();
            for candidate in self
                .index
                .query([left, top, back - Z_EPS], [right, bottom, f64::INFINITY])
            {
                let occluder = &self.opaque[candidate];
                if Some(occluder.owner) == owner {
                    continue;
                }
                let front = occluder.face.depth.unwrap();
                // Apply the same earlier-object tie rule as GL_GREATER.
                let epsilon = if owner.is_some_and(|id| occluder.owner < id) {
                    -Z_EPS
                } else {
                    Z_EPS
                };
                let limit = if occluder.atom { atom_limit } else { None };
                for reference in [Some(depth), limit].into_iter().flatten() {
                    let cutoff = [
                        front[0] - reference[0],
                        front[1] - reference[1],
                        front[2] - reference[2] - epsilon,
                    ];
                    for piece in visible.drain(..) {
                        if overlaps(piece.bounds, occluder.face.bounds, XY_EPS) {
                            if let Some(remainder) =
                                difference(&piece.points, &occluder.face.planes, cutoff)
                            {
                                changed = true;
                                next.extend(remainder.into_iter().map(VisiblePiece::new));
                                continue;
                            }
                        }
                        next.push(piece);
                    }
                    std::mem::swap(&mut visible, &mut next);
                }
                if visible.is_empty() {
                    break;
                }
            }
            output.extend(visible.into_iter().map(|piece| piece.points));
        }
        changed.then_some(output)
    }
}

fn arc_footprint(arc: &[f64], width: f64, depth_bias: f64) -> Vec<Polygon3> {
    // Limit the chord error in screen coordinates and depth. Overlapping
    // strips leave room for the curve and the square ends of the SVG stroke.
    const FLATNESS: f64 = 0.04;
    let [cx, cy, cz, ux, uy, uz, vx, vy, vz, lo, hi] = <[f64; 11]>::try_from(arc).unwrap();
    let radius = ux.hypot(uy).hypot(uz) + vx.hypot(vy).hypot(vz);
    let step = (8. * FLATNESS / radius).sqrt().min(PI / 16.);
    let count = (((hi - lo) / step).ceil() as usize).clamp(1, 8192);
    let sample = |t: f64| {
        let (s, c) = t.sin_cos();
        [
            cx + ux * c + vx * s,
            cy + uy * c + vy * s,
            cz + uz * c + vz * s + depth_bias,
        ]
    };
    let mut previous = sample(lo);
    let mut strips = Vec::with_capacity(count);
    let half_width = width * 0.5;
    for i in 1..=count {
        let next = sample(lo + (hi - lo) * i as f64 / count as f64);
        let dx = next[0] - previous[0];
        let dy = next[1] - previous[1];
        let length = dx.hypot(dy);
        if length > XY_EPS {
            let tx = dx / length;
            let ty = dy / length;
            let across = half_width + FLATNESS;
            let start_cap = if i == 1 { across } else { FLATNESS };
            let end_cap = if i == count { across } else { FLATNESS };
            let corner = |p: P3, along: f64, side: f64| {
                [
                    p[0] + tx * along - ty * side,
                    p[1] + ty * along + tx * side,
                    p[2],
                ]
            };
            strips.push(vec![
                corner(previous, -start_cap, -across),
                corner(next, end_cap, -across),
                corner(next, end_cap, across),
                corner(previous, -start_cap, across),
            ]);
        }
        previous = next;
    }
    strips
}

fn projected_polygon(surface: &Primitive) -> Polygon2 {
    surface.points.iter().map(|p| [p[0], p[1]]).collect()
}

struct VisiblePiece {
    points: Polygon2,
    bounds: Bounds,
}

impl VisiblePiece {
    fn new(points: Polygon2) -> Self {
        let bounds = polygon_bounds(&points);
        Self { points, bounds }
    }
}

fn polygon_bounds(points: &[P2]) -> Bounds {
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for &[x, y] in points {
        bounds[0] = bounds[0].min(x);
        bounds[1] = bounds[1].min(y);
        bounds[2] = bounds[2].max(x);
        bounds[3] = bounds[3].max(y);
    }
    bounds
}

struct VisibleMask {
    regions: Vec<Polygon2>,
    bounds: (P3, P3),
    index: SpatialIndex,
}

impl VisibleMask {
    fn new(regions: Vec<Polygon2>) -> Self {
        let (mut low, mut high) = (
            [f64::INFINITY, f64::INFINITY, 0.],
            [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.],
        );
        let index = SpatialIndex::from_boxes(regions.iter().map(|region| {
            let [left, top, right, bottom] = polygon_bounds(region);
            let start = [left, top, 0.];
            let end = [right, bottom, 0.];
            for axis in 0..2 {
                low[axis] = low[axis].min(start[axis]);
                high[axis] = high[axis].max(end[axis]);
            }
            (start, end)
        }));
        Self {
            regions,
            bounds: (low, high),
            index,
        }
    }

    fn crop(&self, surface: &Primitive) -> Option<Primitive> {
        let (low, high) = self.bounds;
        let mut points = surface.points.clone();
        for axis in 0..2 {
            points = halfspace(&points, |p| p[axis] - low[axis] + XY_EPS);
            points = halfspace(&points, |p| high[axis] - p[axis] + XY_EPS);
        }
        let mut cropped = face(points)?;
        cropped.depth = surface.depth;
        Some(cropped)
    }

    fn clip(&mut self, surface: &Primitive) -> Vec<Polygon2> {
        let [left, top, right, bottom] = surface.bounds;
        let mut output = Vec::new();
        for id in self.index.query([left, top, 0.], [right, bottom, 0.]) {
            let mut piece = self.regions[id].clone();
            for &plane in &surface.planes {
                piece = halfspace(&piece, |point| plane_value(plane, point));
                if piece.len() < 3 {
                    break;
                }
            }
            if area(&piece) > XY_EPS {
                output.push(piece);
            }
        }
        output
    }
}

struct Layer {
    id: usize,
    face: Primitive,
}

fn relation(layer: &Layer, plane: P3) -> (bool, bool) {
    let mut behind = false;
    let mut in_front = false;
    for &point in &layer.face.points {
        let distance = point[2] - plane_value(plane, [point[0], point[1]]);
        behind |= distance < -Z_EPS;
        in_front |= distance > Z_EPS;
    }
    (behind, in_front)
}

fn splitter(layers: &[Layer]) -> usize {
    let stride = (layers.len() / 9).max(1);
    layers
        .iter()
        .enumerate()
        .step_by(stride)
        .min_by_key(|(_, candidate)| {
            let plane = candidate.face.depth.unwrap();
            let (mut front, mut back, mut split) = (0usize, 0usize, 0usize);
            for layer in layers {
                let (behind, in_front) = relation(layer, plane);
                front += usize::from(in_front);
                back += usize::from(behind);
                split += usize::from(behind && in_front);
            }
            front.abs_diff(back) + 24 * split
        })
        .unwrap()
        .0
}

enum Task {
    Order(Vec<Layer>),
    Partition(Vec<Layer>),
    Paint(Vec<Layer>),
}

fn paint_groups(layers: Vec<Layer>) -> Vec<Vec<Layer>> {
    let bounds = |layer: &Layer| {
        let [left, top, right, bottom] = layer.face.bounds;
        ([left, top, 0.], [right, bottom, 0.])
    };
    let mut index = SpatialIndex::from_boxes(layers.iter().map(bounds));
    let mut front = vec![Vec::new(); layers.len()];
    let mut back = vec![Vec::new(); layers.len()];
    let (mut overlap, mut scratch) = (Vec::new(), Vec::new());
    let mut precedes = |behind: usize, ahead: usize| {
        front[behind].push(ahead);
        back[ahead].push(behind);
    };
    for (i, layer) in layers.iter().enumerate() {
        let (low, high) = bounds(layer);
        for j in index.query(low, high).into_iter().filter(|&j| j > i) {
            let Some((low, high)) =
                clip_faces(&layer.face, &layers[j].face, 0., &mut overlap, &mut scratch)
            else {
                continue;
            };
            if area(&overlap) <= XY_EPS {
                continue;
            }
            if low < -Z_EPS || high <= Z_EPS {
                precedes(i, j);
            }
            if high > Z_EPS {
                precedes(j, i);
            }
        }
    }

    // Collapse strongly connected components in back-to-front order.
    // Only a cyclic component needs geometric splitting.
    let mut visited = vec![false; layers.len()];
    let mut finished = Vec::with_capacity(layers.len());
    let mut visit = Vec::new();
    for root in 0..layers.len() {
        if std::mem::replace(&mut visited[root], true) {
            continue;
        }
        visit.push((root, front[root].iter()));
        while let Some((node, adjacent)) = visit.last_mut() {
            if let Some(&next) = adjacent.next() {
                if !std::mem::replace(&mut visited[next], true) {
                    visit.push((next, front[next].iter()));
                }
            } else {
                finished.push(*node);
                visit.pop();
            }
        }
    }
    let mut layers = layers.into_iter().map(Some).collect::<Vec<_>>();
    let mut groups = Vec::new();
    let mut visit = Vec::new();
    for root in finished.into_iter().rev() {
        let Some(layer) = layers[root].take() else {
            continue;
        };
        let mut group = vec![layer];
        visit.push(root);
        while let Some(node) = visit.pop() {
            for &next in &back[node] {
                if let Some(layer) = layers[next].take() {
                    group.push(layer);
                    visit.push(next);
                }
            }
        }
        if group.len() > 1 {
            group.sort_unstable_by_key(|layer| layer.id);
        }
        groups.push(group);
    }
    groups
}

fn order_layers(layers: Vec<Layer>) -> Vec<Layer> {
    let mut result = Vec::new();
    let mut stack = vec![Task::Order(layers)];
    while let Some(task) = stack.pop() {
        let layers = match task {
            Task::Order(layers) if layers.len() > 1 => {
                stack.extend(paint_groups(layers).into_iter().rev().map(Task::Partition));
                continue;
            }
            Task::Partition(layers) if layers.len() > 1 => layers,
            Task::Paint(layers) | Task::Order(layers) | Task::Partition(layers) => {
                result.extend(layers);
                continue;
            }
        };
        let split_at = splitter(&layers);
        let plane = layers[split_at].face.depth.unwrap();
        let mut back = Vec::new();
        let mut coplanar = Vec::new();
        let mut front = Vec::new();
        for (position, layer) in layers.into_iter().enumerate() {
            if position == split_at {
                coplanar.push(layer);
                continue;
            }
            match relation(&layer, plane) {
                (true, false) => back.push(layer),
                (false, true) => front.push(layer),
                (false, false) => coplanar.push(layer),
                (true, true) => {
                    let signed = |p: P3| p[2] - plane_value(plane, [p[0], p[1]]);
                    for (sign, side) in [(-1.0, &mut back), (1.0, &mut front)] {
                        let points = halfspace(&layer.face.points, |point| sign * signed(point));
                        if let Some(mut face) = face(points) {
                            face.depth = layer.face.depth;
                            side.push(Layer { id: layer.id, face });
                        }
                    }
                }
            }
        }
        stack.push(Task::Order(front));
        stack.push(Task::Paint(coplanar));
        stack.push(Task::Order(back));
    }
    result
}

/// Split intersecting projected polygons and traverse their planes back to front.
#[pyfunction]
pub fn svg_order(py: Python<'_>, polygons: Vec<Polygon3>) -> Vec<(usize, Polygon3)> {
    py.detach(|| {
        let layers = polygons
            .into_iter()
            .enumerate()
            .filter_map(|(id, points)| {
                Some(Layer {
                    id,
                    face: face(points)?,
                })
            })
            .collect::<Vec<_>>();
        order_layers(layers)
            .into_iter()
            .map(|layer| (layer.id, layer.face.points))
            .collect()
    })
}
