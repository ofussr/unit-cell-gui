//! View-dependent hatch geometry and texture-buffer records.
mod octahedron;

use super::{P2, P3};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::collections::{BTreeMap, BTreeSet};

type Edge = [usize; 2];
type Stroke = [P3; 2];
type FaceStrokes = Vec<(usize, Vec<Stroke>)>;
type Record = [f32; 4];

const EPSILON: f64 = 1e-12;
const VERTEX_TOLERANCE: f64 = 0.01;
const MAX_PITCH_STROKES: f64 = 4096.0;
const MAX_TEXELS: usize = 1 << 24;

fn add(a: P3, b: P3) -> P3 {
    std::array::from_fn(|i| a[i] + b[i])
}

fn sub(a: P3, b: P3) -> P3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn scale(a: P3, factor: f64) -> P3 {
    a.map(|x| x * factor)
}

fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: P3, b: P3) -> P3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: P3) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: P3) -> Option<P3> {
    let length = norm(a);
    (length > EPSILON).then(|| a.map(|x| x / length))
}

fn interpolate(a: P3, b: P3, t: f64) -> P3 {
    add(a, scale(sub(b, a), t))
}

fn mean(points: &[P3]) -> P3 {
    points
        .iter()
        .copied()
        .fold([0.0; 3], add)
        .map(|x| x / points.len() as f64)
}

fn normal(points: &[P3]) -> P3 {
    let n = cross(sub(points[1], points[0]), sub(points[2], points[0]));
    let length = norm(n);
    if length > 0.0 {
        n.map(|x| x / length)
    } else {
        [0.0; 3]
    }
}

fn extrema(values: impl IntoIterator<Item = f64>) -> (f64, f64) {
    values
        .into_iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), x| {
            (low.min(x), high.max(x))
        })
}

fn rounded(value: f64, factor: f64) -> f64 {
    (value * factor).round_ties_even() / factor
}

fn median_sorted(values: &[f64]) -> f64 {
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

fn face_edges(face: &[usize]) -> impl Iterator<Item = Edge> + '_ {
    face.iter()
        .copied()
        .zip(face.iter().copied().cycle().skip(1))
        .map(|(a, b)| [a, b])
}

fn edge_owners(faces: &[Vec<usize>]) -> Vec<(Edge, Vec<usize>)> {
    let mut indices = BTreeMap::new();
    let mut edges = Vec::<(Edge, Vec<usize>)>::new();
    for (i, face) in faces.iter().enumerate() {
        for mut edge in face_edges(face) {
            edge.sort_unstable();
            let index = *indices.entry(edge).or_insert_with(|| {
                edges.push((edge, Vec::new()));
                edges.len() - 1
            });
            edges[index].1.push(i);
        }
    }
    edges
}

fn max_by_first<T: Copy>(values: impl IntoIterator<Item = T>, key: impl Fn(T) -> f64) -> T {
    // Python and NumPy both keep the first item at equal depth.
    values
        .into_iter()
        .reduce(|a, b| if key(b) > key(a) { b } else { a })
        .unwrap()
}

struct Geometry {
    vertices: Vec<P3>,
    faces: Vec<Vec<usize>>,
    visible: Vec<usize>,
    normals: Vec<Option<P3>>,
}

impl Geometry {
    fn points(&self, i: usize) -> Vec<P3> {
        self.faces[i].iter().map(|&j| self.vertices[j]).collect()
    }

    fn anchor(&self) -> Option<usize> {
        (!self.visible.is_empty()).then(|| {
            max_by_first(self.visible.iter().copied(), |i| {
                self.normals[i].unwrap()[2]
            })
        })
    }

    fn normalize(&self, world: &[P3]) -> Option<(Self, Vec<usize>)> {
        let tolerance_squared = VERTEX_TOLERANCE * VERTEX_TOLERANCE;
        let mut groups = Vec::<Vec<usize>>::new();
        let mut indices = Vec::with_capacity(world.len());
        // Complete-link grouping prevents a chain of close points from merging
        // endpoints whose distance exceeds the absolute world-space tolerance.
        for (i, &point) in world.iter().enumerate() {
            let group = groups.iter().position(|group| {
                group.iter().all(|&j| {
                    let delta = sub(point, world[j]);
                    dot(delta, delta) < tolerance_squared
                })
            });
            let index = group.unwrap_or(groups.len());
            if group.is_none() {
                groups.push(Vec::new());
            }
            groups[index].push(i);
            indices.push(index);
        }
        if groups.len() == world.len() {
            return None;
        }
        let vertices: Vec<_> = groups
            .iter()
            .map(|group| {
                let points: Vec<_> = group.iter().map(|&i| self.vertices[i]).collect();
                mean(&points)
            })
            .collect();

        let mut faces = Vec::new();
        let mut original = Vec::new();
        let mut normals = Vec::new();
        let mut visible = Vec::new();
        let mut seen = BTreeSet::new();
        let originally_visible: BTreeSet<_> = self.visible.iter().copied().collect();
        for (i, face) in self.faces.iter().enumerate() {
            let mut key = BTreeSet::new();
            let face: Vec<_> = face
                .iter()
                .map(|&j| indices[j])
                .filter(|&j| key.insert(j))
                .collect();
            if face.len() < 3 || seen.contains(&key) {
                continue;
            }
            let Some(original_normal) = self.normals[i] else {
                continue;
            };
            let points: Vec<_> = face.iter().map(|&j| vertices[j]).collect();
            let centre = mean(&points);
            let area = face_edges(&face)
                .map(|[a, b]| cross(sub(vertices[a], centre), sub(vertices[b], centre)))
                .fold([0.0; 3], add);
            let Some(mut n) = unit(area) else { continue };
            if dot(n, original_normal) < 0.0 {
                n = scale(n, -1.0);
            }
            if originally_visible.contains(&i) && n[2] > 1e-9 {
                visible.push(faces.len());
            }
            faces.push(face);
            original.push(i);
            normals.push(Some(n));
            seen.insert(key);
        }
        Some((
            Self {
                vertices,
                faces,
                visible,
                normals,
            },
            original,
        ))
    }

    fn initial_direction(&self, face: &[usize]) -> P3 {
        let v = &self.vertices;
        let apex = max_by_first(face.iter().copied(), |i| v[i][2]);
        let [a, b] = if face.len() == 4 {
            let k = face.iter().position(|&i| i == apex).unwrap();
            [face[(k + 3) % 4], face[(k + 1) % 4]]
        } else {
            max_by_first(
                face_edges(face).filter(|edge| !edge.contains(&apex)),
                |[a, b]| {
                    let midpoint = scale(add(v[a], v[b]), 0.5);
                    let delta = sub(midpoint, v[apex]);
                    (delta[0] * delta[0] + delta[1] * delta[1]).sqrt()
                },
            )
        };
        unit(sub(v[b], v[a])).unwrap_or([0.0; 3])
    }

    fn non_octahedral(&self, divisions: usize) -> FaceStrokes {
        let Some(anchor) = self.anchor() else {
            return Vec::new();
        };
        let blank = (self.normals[anchor].unwrap()[2] >= 0.999).then_some(anchor);
        let mut adjacency = vec![Vec::<(Edge, usize)>::new(); self.faces.len()];
        let visible: BTreeSet<_> = self.visible.iter().copied().collect();
        for (edge, owners) in edge_owners(&self.faces) {
            let owners: Vec<_> = owners.into_iter().filter(|i| visible.contains(i)).collect();
            for &i in &owners {
                adjacency[i].extend(owners.iter().filter(|&&j| j != i).map(|&j| (edge, j)));
            }
        }

        let vertices = &self.vertices;
        let visible_vertices: BTreeSet<_> = self
            .visible
            .iter()
            .flat_map(|&i| self.faces[i].iter().copied())
            .collect();
        let nearest = max_by_first(visible_vertices.iter().copied(), |j| vertices[j][2]);
        let (low, high) = extrema(vertices.iter().map(|v| v[2]));
        let depth_tol = EPSILON.max((high - low) * 1e-9);
        let near: BTreeSet<_> = visible_vertices
            .into_iter()
            .filter(|&j| vertices[nearest][2] - vertices[j][2] <= depth_tol)
            .collect();
        let mut depths = vec![0.0; self.faces.len()];
        let mut base_normals = vec![[0.0; 3]; self.faces.len()];
        for &i in &self.visible {
            depths[i] = self.faces[i].iter().map(|&j| vertices[j][2]).sum::<f64>()
                / self.faces[i].len() as f64;
            base_normals[i] = normal(&self.points(i));
        }
        let deepest_first = |a: usize, b: usize| depths[b].total_cmp(&depths[a]).then(a.cmp(&b));
        let mut order = self.visible.clone();
        order.sort_by(|&a, &b| deepest_first(a, b));

        // Initial directions use the depth-ordered propagation of the original
        // renderer, before any edge crossings have been calculated.
        let mut directions = vec![None; self.faces.len()];
        for &i in &order {
            if Some(i) == blank {
                continue;
            }
            let initial = self.initial_direction(&self.faces[i]);
            let edge_to_blank = adjacency[i].iter().rev().find(|&&(_, j)| Some(j) == blank);
            let mut direction = initial;
            if let Some(&([a, b], _)) = edge_to_blank {
                direction = unit(sub(vertices[b], vertices[a])).unwrap_or(initial);
            } else if !self.faces[i].iter().any(|j| near.contains(j)) {
                let parent = adjacency[i]
                    .iter()
                    .rev()
                    .filter(|&&(_, j)| directions[j].is_some() && depths[j] > depths[i] + depth_tol)
                    .min_by(|&&(_, a), &&(_, b)| deepest_first(a, b));
                if let Some(&([a, b], j)) = parent {
                    direction = transport(
                        directions[j].unwrap(),
                        sub(vertices[b], vertices[a]),
                        base_normals[j],
                        base_normals[i],
                    );
                }
            }
            directions[i] = Some(direction);
        }

        let fractions = equal_fractions(divisions);
        let legacy = |i: usize| {
            let count = if self.faces[i].len() == 4 {
                2 * divisions + 1
            } else {
                divisions
            };
            parallel_strokes(
                &self.points(i),
                base_normals[i],
                directions[i].unwrap(),
                count,
            )
        };
        let mut result = vec![None; self.faces.len()];
        let mut result_order = Vec::new();
        if let Some(i) = blank {
            result[i] = Some(Vec::new());
            result_order.push(i);
        }
        // Establish every seed before considering any dependant of the fan.
        for &i in &self.visible {
            if Some(i) == blank {
                continue;
            }
            let face = &self.faces[i];
            let strokes = if face.iter().any(|j| near.contains(j)) {
                let apex = if face.contains(&nearest) {
                    nearest
                } else {
                    max_by_first(face.iter().copied(), |j| vertices[j][2])
                };
                match face.len() {
                    3 => triangle(vertices, face, apex, &fractions),
                    4 | 5 => split_seed(vertices, face, apex, self.normals[i].unwrap(), &fractions),
                    _ => legacy(i),
                }
            } else if adjacency[i].iter().any(|&(_, j)| Some(j) == blank) {
                legacy(i)
            } else {
                continue;
            };
            result[i] = Some(strokes);
            result_order.push(i);
        }

        let neighbours = |i: usize, result: &[Option<Vec<Stroke>>]| {
            let mut neighbours: Vec<_> = adjacency[i]
                .iter()
                .filter_map(|&([a, b], j)| {
                    let strokes = result[j].as_ref().filter(|_| Some(j) != blank)?;
                    let edge = sub(vertices[b], vertices[a]);
                    let length = norm(edge);
                    let weight = if length > EPSILON {
                        (edge[0] * edge[0] + edge[1] * edge[1]).sqrt() / length
                    } else {
                        0.0
                    };
                    Some(Neighbour {
                        edge: [a, b],
                        weight,
                        face: j,
                        marks: edge_marks(strokes, vertices[a], vertices[b]),
                    })
                })
                .collect();
            neighbours.sort_by(|a, b| {
                b.weight
                    .total_cmp(&a.weight)
                    .then(deepest_first(a.face, b.face))
                    .then(a.edge.cmp(&b.edge))
            });
            neighbours
        };

        let mut dependent_triangles = Vec::new();
        for i in order {
            if result[i].is_some() {
                continue;
            }
            let ns = neighbours(i, &result);
            let mut direction = directions[i].unwrap();
            let mut parent_step = None;
            let n = self.normals[i].unwrap();
            if let Some(parent) = ns.first() {
                let [a, b] = parent.edge.map(|j| vertices[j]);
                let j = parent.face;
                let strokes = result[j].as_ref().unwrap();
                let parent_direction = stroke_direction(strokes, directions[j].unwrap(), a, b);
                let parent_normal = self.normals[j].unwrap();
                direction = transport(parent_direction, sub(b, a), parent_normal, n);
                parent_step = stroke_pitch(strokes, parent_normal, parent_direction);
            }
            let face = &self.faces[i];
            let strokes = match face.len() {
                3 => {
                    dependent_triangles.push((i, direction));
                    dependent_triangle(vertices, face, &ns, direction, &fractions, false).0
                }
                4 | 5 if !ns.is_empty() => {
                    dependent_polygon(vertices, &self.points(i), n, direction, &ns[0], parent_step)
                        .unwrap_or_else(|| legacy(i))
                }
                _ => legacy(i),
            };
            result[i] = Some(strokes);
            result_order.push(i);
        }

        // A later neighbour can supply a second edge. Only dependent triangles
        // can change here, and only if all their known edges agree better.
        for (i, direction) in dependent_triangles {
            let ns = neighbours(i, &result);
            let (candidate, cost) =
                dependent_triangle(vertices, &self.faces[i], &ns, direction, &fractions, true);
            if cost < neighbour_cost(vertices, &ns, result[i].as_ref().unwrap()) {
                result[i] = Some(candidate);
            }
        }
        result_order
            .into_iter()
            .map(|i| (i, result[i].take().unwrap()))
            .collect()
    }

    fn segments(&self, world: &[P3], divisions: usize) -> FaceStrokes {
        let Some((geometry, original)) = self.normalize(world) else {
            return self.non_octahedral(divisions);
        };
        let mut results: BTreeMap<_, _> = geometry
            .non_octahedral(divisions)
            .into_iter()
            .map(|(i, strokes)| (original[i], strokes))
            .collect();
        self.visible
            .iter()
            .map(|i| (*i, results.remove(i).unwrap_or_default()))
            .collect()
    }
}

fn transport(direction: P3, edge: P3, source: P3, target: P3) -> P3 {
    let Some(along) = unit(edge) else {
        return direction;
    };
    let transported = add(
        scale(along, dot(direction, along)),
        scale(cross(target, along), dot(direction, cross(source, along))),
    );
    unit(transported).unwrap_or(direction)
}

fn equal_fractions(divisions: usize) -> Vec<f64> {
    (1..=divisions)
        .map(|step| step as f64 / (divisions as f64 + 1.0))
        .collect()
}

fn triangle(vertices: &[P3], face: &[usize], apex: usize, fractions: &[f64]) -> Vec<Stroke> {
    let mut base = face.iter().copied().filter(|&i| i != apex);
    triangle_at(
        vertices[apex],
        vertices[base.next().unwrap()],
        vertices[base.next().unwrap()],
        fractions,
    )
}

fn triangle_at(a: P3, b: P3, c: P3, fractions: &[f64]) -> Vec<Stroke> {
    fractions
        .iter()
        .map(|&t| [interpolate(a, b, t), interpolate(a, c, t)])
        .collect()
}

fn clip_hits(points: &[P3], sides: &[f64], tolerance: f64) -> Vec<P3> {
    let mut hits = Vec::new();
    for (i, &a) in points.iter().enumerate() {
        let j = (i + 1) % points.len();
        let (x, y) = (sides[i], sides[j]);
        if x.abs() <= tolerance {
            hits.push(a);
        }
        if x * y < 0.0 {
            hits.push(interpolate(a, points[j], x / (x - y)));
        }
    }
    hits
}

fn farthest_pair<T: Copy>(points: &[T], distance: impl Fn(T, T) -> f64) -> Option<[T; 2]> {
    let mut result = None;
    let mut longest = -1.0;
    for (i, &a) in points.iter().enumerate() {
        for &b in &points[i + 1..] {
            let length = distance(a, b);
            if length > longest {
                longest = length;
                result = Some([a, b]);
            }
        }
    }
    result
}

fn clip(points: &[P3], centre: P3, direction: P3, normal: P3) -> Option<Stroke> {
    let across = unit(cross(normal, direction))?;
    let sides: Vec<_> = points
        .iter()
        .map(|&p| dot(sub(p, centre), across))
        .collect();
    let tolerance = points
        .iter()
        .map(|&p| norm(sub(p, points[0])) * 1e-10)
        .fold(EPSILON, f64::max);
    let hits = clip_hits(points, &sides, tolerance);
    if hits.len() < 2 {
        return None;
    }
    let first = max_by_first(hits.iter().copied(), |p| -dot(sub(p, centre), direction));
    let last = max_by_first(hits.iter().copied(), |p| dot(sub(p, centre), direction));
    (norm(sub(first, last)) > tolerance).then_some([first, last])
}

fn parallel_strokes(points: &[P3], normal: P3, direction: P3, count: usize) -> Vec<Stroke> {
    let Some(across) = unit(cross(normal, direction)) else {
        return Vec::new();
    };
    let origin = points[0];
    let values: Vec<_> = points
        .iter()
        .map(|&p| dot(sub(p, origin), across))
        .collect();
    let (low, high) = extrema(values.iter().copied());
    let tolerance = points
        .iter()
        .map(|&p| norm(sub(p, origin)) * 1e-10)
        .fold(EPSILON, f64::max);
    if high - low <= tolerance {
        return Vec::new();
    }
    (1..=count)
        .filter_map(|step| {
            let level = low + step as f64 * (high - low) / (count as f64 + 1.0);
            let sides: Vec<_> = values.iter().map(|v| v - level).collect();
            let mut unique = Vec::new();
            for hit in clip_hits(points, &sides, tolerance) {
                if unique
                    .iter()
                    .all(|&other| norm(sub(hit, other)) > tolerance)
                {
                    unique.push(hit);
                }
            }
            let [a, b] = farthest_pair(&unique, |a, b| norm(sub(a, b)))?;
            (norm(sub(a, b)) > tolerance).then_some([a, b])
        })
        .collect()
}

fn split_seed(
    vertices: &[P3],
    face: &[usize],
    apex: usize,
    normal: P3,
    fractions: &[f64],
) -> Vec<Stroke> {
    let k = face.iter().position(|&i| i == apex).unwrap();
    let remainder: Vec<_> = (1..face.len())
        .map(|offset| vertices[face[(k + offset) % face.len()]])
        .collect();
    let a = vertices[apex];
    let b = remainder[0];
    let e = *remainder.last().unwrap();
    let mut strokes = triangle_at(a, b, e, fractions);
    strokes.push([b, e]);

    let Some(direction) = unit(sub(e, b)) else {
        return strokes;
    };
    let Some(mut across) = unit(cross(normal, direction)) else {
        return strokes;
    };
    if dot(sub(a, b), across) > 0.0 {
        across = scale(across, -1.0);
    }
    let mut pitch = -dot(sub(a, b), across) / (fractions.len() as f64 + 1.0);
    let width = remainder
        .iter()
        .map(|&p| dot(sub(p, b), across))
        .fold(f64::NEG_INFINITY, f64::max);
    if width <= EPSILON {
        return strokes;
    }
    if pitch <= EPSILON || width / pitch > MAX_PITCH_STROKES {
        pitch = width / (fractions.len() as f64 + 1.0);
    }

    let mut theta = 0.0;
    if face.len() == 5 {
        if let Some(mut target) = unit(sub(remainder[2], remainder[1])) {
            if dot(target, direction) < 0.0 {
                target = scale(target, -1.0);
            }
            theta = dot(normal, cross(direction, target)).atan2(dot(direction, target));
        }
    }
    for k in 1..(width / pitch - 1e-10).ceil() as usize {
        let centre = add(b, scale(across, k as f64 * pitch));
        let Some([first, last]) = clip(&remainder, centre, direction, normal) else {
            continue;
        };
        if face.len() == 5 {
            let alpha = theta * k as f64 * pitch / width;
            let dr = add(
                scale(direction, alpha.cos()),
                scale(cross(normal, direction), alpha.sin()),
            );
            strokes.extend(clip(&remainder, scale(add(first, last), 0.5), dr, normal));
        } else {
            strokes.push([first, last]);
        }
    }
    strokes
}

fn edge_marks(strokes: &[Stroke], a: P3, b: P3) -> Vec<f64> {
    let edge = sub(b, a);
    let square = dot(edge, edge);
    if square <= 1e-24 {
        return Vec::new();
    }
    let tolerance = 1e-9_f64.max(square.sqrt() * 1e-7);
    let mut marks: Vec<_> = strokes
        .iter()
        .flatten()
        .filter_map(|&point| {
            let delta = sub(point, a);
            let t = dot(delta, edge) / square;
            (t > 1e-7 && t < 1.0 - 1e-7 && norm(sub(delta, scale(edge, t))) < tolerance)
                .then(|| rounded(t, 1e12))
        })
        .collect();
    marks.sort_by(f64::total_cmp);
    marks.dedup();
    marks
}

fn edge_loss(a: &[f64], b: &[f64]) -> f64 {
    if a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| (x - y).abs() <= 1e-9) {
        return 0.0;
    }
    if a.is_empty() || b.is_empty() {
        return (a.len() + b.len()) as f64;
    }
    let spacing = 1.0 / (a.len().max(b.len()) as f64 + 1.0);
    let mut previous: Vec<_> = (0..=b.len()).map(|i| i as f64).collect();
    let mut current = vec![0.0; b.len() + 1];
    for (i, &x) in a.iter().enumerate() {
        current[0] = (i + 1) as f64;
        for (j, &y) in b.iter().enumerate() {
            current[j + 1] = (previous[j + 1] + 1.0)
                .min(current[j] + 1.0)
                .min(previous[j] + (x - y).abs() / spacing);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()]
}

struct Neighbour {
    edge: Edge,
    face: usize,
    weight: f64,
    marks: Vec<f64>,
}

fn neighbour_cost(vertices: &[P3], neighbours: &[Neighbour], strokes: &[Stroke]) -> f64 {
    let cost: f64 = neighbours
        .iter()
        .map(|n| {
            let [a, b] = n.edge.map(|i| vertices[i]);
            n.weight * edge_loss(&edge_marks(strokes, a, b), &n.marks)
        })
        .sum();
    rounded(cost, 1e9)
}

fn stroke_direction(strokes: &[Stroke], fallback: P3, a: P3, b: P3) -> P3 {
    let mut best = None;
    let mut best_distance = f64::INFINITY;
    for stroke in strokes {
        if let Some(&t) = edge_marks(std::slice::from_ref(stroke), a, b).first() {
            let distance = (t - 0.5).abs();
            if distance < best_distance {
                best = Some(stroke);
                best_distance = distance;
            }
        }
    }
    best.and_then(|&[a, b]| unit(sub(b, a)))
        .or_else(|| strokes.first().and_then(|&[a, b]| unit(sub(b, a))))
        .unwrap_or(fallback)
}

fn stroke_pitch(strokes: &[Stroke], normal: P3, direction: P3) -> Option<f64> {
    let axis = unit(cross(normal, direction))?;
    let mut levels: Vec<_> = strokes
        .iter()
        .map(|&[a, b]| dot(scale(add(a, b), 0.5), axis))
        .collect();
    levels.sort_by(f64::total_cmp);
    let mut steps: Vec<_> = levels
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&step| step > EPSILON)
        .collect();
    steps.sort_by(f64::total_cmp);
    (!steps.is_empty()).then(|| median_sorted(&steps))
}

fn dependent_triangle(
    vertices: &[P3],
    face: &[usize],
    neighbours: &[Neighbour],
    direction: P3,
    fractions: &[f64],
    all_sides: bool,
) -> (Vec<Stroke>, f64) {
    let mut apices: Vec<_> = face
        .iter()
        .map(|&apex| {
            let mut base = face.iter().copied().filter(|&i| i != apex);
            let b = vertices[base.next().unwrap()];
            let c = vertices[base.next().unwrap()];
            let angle = unit(sub(c, b)).map_or(-1.0, |d| dot(d, direction).abs());
            (apex, rounded(angle, 1e12))
        })
        .collect();
    apices.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if !all_sides {
        apices.truncate(1);
    } else {
        let compatible = |apex| {
            neighbours
                .iter()
                .all(|n| n.marks.is_empty() || n.edge.contains(&apex))
        };
        if apices.iter().any(|&(apex, _)| compatible(apex)) {
            apices.retain(|&(apex, _)| compatible(apex));
        }
    }
    let mut best = (Vec::new(), f64::INFINITY);
    let mut consider = |apex, fractions: &[f64]| {
        let strokes = triangle(vertices, face, apex, fractions);
        let cost = neighbour_cost(vertices, neighbours, &strokes);
        if cost < best.1 {
            best = (strokes, cost);
        }
    };
    for (apex, _) in apices {
        consider(apex, fractions);
        for n in neighbours
            .iter()
            .filter(|n| !n.marks.is_empty() && n.edge.contains(&apex))
        {
            if apex == n.edge[0] {
                consider(apex, &n.marks);
            } else {
                let reversed: Vec<_> = n.marks.iter().rev().map(|&t| 1.0 - t).collect();
                consider(apex, &reversed);
            }
        }
    }
    best
}

fn dependent_polygon(
    vertices: &[P3],
    points: &[P3],
    normal: P3,
    direction: P3,
    parent: &Neighbour,
    parent_step: Option<f64>,
) -> Option<Vec<Stroke>> {
    let [a, b] = parent.edge.map(|i| vertices[i]);
    let across = unit(cross(normal, direction))?;
    let origin = points[0];
    let (low, high) = extrema(points.iter().map(|&p| dot(sub(p, origin), across)));
    if high - low <= EPSILON {
        return Some(Vec::new());
    }
    let mut levels: Vec<_> = parent
        .marks
        .iter()
        .map(|&t| dot(sub(interpolate(a, b, t), origin), across))
        .collect();
    levels.sort_by(f64::total_cmp);
    let step = if levels.len() >= 2 && levels[levels.len() - 1] - levels[0] > EPSILON {
        let mut gaps: Vec<_> = levels.windows(2).map(|w| w[1] - w[0]).collect();
        gaps.sort_by(f64::total_cmp);
        median_sorted(&gaps)
    } else {
        if levels.is_empty() {
            // A parallel parent stroke supplies an edge phase even when it
            // has no endpoints on the shared edge.
            levels.push(dot(sub(a, origin), across));
        }
        parent_step?
    };
    if step <= EPSILON || (high - low) / step > MAX_PITCH_STROKES {
        return None;
    }
    let (first, last) = (levels[0], levels[levels.len() - 1]);
    levels.extend(
        (1..((first - low).max(0.0) / step).ceil() as usize).map(|k| first - step * k as f64),
    );
    levels.extend(
        (1..((high - last).max(0.0) / step).ceil() as usize).map(|k| last + step * k as f64),
    );
    levels.sort_by(f64::total_cmp);
    Some(
        levels
            .into_iter()
            .filter(|&x| x > low + 1e-10 && x < high - 1e-10)
            .filter_map(|x| clip(points, add(origin, scale(across, x)), direction, normal))
            .collect(),
    )
}

struct GpuFace {
    first: f64,
    pitch: f64,
    tolerance: f64,
    mode: f32,
    vector: P3,
    strokes: usize,
    points: Vec<(P3, f64)>,
}

fn pack_gpu(faces: Vec<GpuFace>) -> PyResult<(Vec<u8>, usize, usize)> {
    let count = faces.len();
    let size = 3 * count + faces.iter().map(|f| f.points.len()).sum::<usize>();
    if size > MAX_TEXELS {
        return Err(PyValueError::new_err(
            "hatch plan exceeds texture-buffer capacity",
        ));
    }
    let mut records: Vec<Record> = vec![[0.0; 4]; 3 * count];
    records.reserve_exact(size - records.len());
    let mut maximum = 0;
    for (i, face) in faces.into_iter().enumerate() {
        records[3 * i] = [
            records.len() as f32,
            face.points.len() as f32,
            face.strokes as f32,
            face.first as f32,
        ];
        records[3 * i + 1] = [face.pitch as f32, face.tolerance as f32, face.mode, 0.0];
        let [x, y, z] = face.vector.map(|v| v as f32);
        records[3 * i + 2] = [x, y, z, 0.0];
        maximum = maximum.max(face.strokes);
        for ([x, y, z], level) in face.points {
            if [x, y, z].iter().any(|x| !x.is_finite() || x.abs() > 1e30) {
                return Err(PyValueError::new_err("hatch coordinates outside GPU range"));
            }
            records.push([x as f32, y as f32, z as f32, level as f32]);
        }
    }
    Ok((
        records
            .into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect(),
        count,
        maximum,
    ))
}

#[pyfunction]
pub fn hatch_divisions(depths: Vec<f64>, density: f64, grip: f64) -> Vec<f64> {
    let (low, high) = extrema(depths.iter().copied());
    let extent = high - low;
    let density = ((density - 4.0) / (42.0 - 4.0)).clamp(0.0, 1.0);
    let near = 4.0 + 8.0 * density;
    let far = near + (4.0 + 10.0 * density) * (grip / 50.0);
    depths
        .into_iter()
        .map(|z| {
            let depth = if extent.abs() < EPSILON {
                0.5
            } else {
                ((high - z) / extent).clamp(0.0, 1.0)
            };
            let smooth = depth * depth * (3.0 - 2.0 * depth);
            (near + (far - near) * smooth).round_ties_even().max(1.0)
        })
        .collect()
}

#[pyclass(frozen)]
pub struct HatchGeometry {
    geometry: Geometry,
    world: Vec<P3>,
    octahedral: bool,
}

#[pymethods]
impl HatchGeometry {
    #[new]
    fn new(
        world: Vec<P3>,
        vertices: Vec<P3>,
        faces: Vec<Vec<usize>>,
        visible: Vec<usize>,
        normals: Vec<Option<P3>>,
        coordination: usize,
    ) -> PyResult<Self> {
        if world.len() != vertices.len()
            || normals.len() != faces.len()
            || faces
                .iter()
                .any(|face| face.len() < 3 || face.iter().any(|&i| i >= vertices.len()))
            || visible.iter().any(|&i| {
                if normals.get(i).and_then(|n| *n).is_none() {
                    return true;
                }
                let face = &faces[i];
                face[0] == face[1] || face[0] == face[2] || face[1] == face[2]
            })
            || world
                .iter()
                .chain(&vertices)
                .chain(normals.iter().flatten())
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("invalid hatch geometry"));
        }
        let octahedral =
            coordination == 6 && faces.len() == 8 && faces.iter().all(|f| f.len() == 3);
        Ok(Self {
            geometry: Geometry {
                vertices,
                faces,
                visible,
                normals,
            },
            world,
            octahedral,
        })
    }

    fn segments(&self, py: Python<'_>, divisions: usize) -> PyResult<FaceStrokes> {
        check_divisions(divisions)?;
        Ok(py.detach(|| self.geometry.segments(&self.world, divisions)))
    }

    fn octahedral_screen_strokes(
        &self,
        py: Python<'_>,
        projected: Vec<P2>,
        divisions: usize,
    ) -> PyResult<Vec<(usize, Vec<[P2; 2]>)>> {
        check_divisions(divisions)?;
        self.validate_projected(&projected)?;
        Ok(py.detach(|| {
            self.geometry
                .octahedral_screen_strokes(&projected, divisions)
        }))
    }

    fn gpu_plan<'py>(
        &self,
        py: Python<'py>,
        projected: Vec<P2>,
        divisions: usize,
        lift: f64,
    ) -> PyResult<(Bound<'py, PyBytes>, usize, usize)> {
        check_divisions(divisions)?;
        if self.octahedral {
            self.validate_projected(&projected)?;
        }
        let (records, faces, max) = py.detach(|| {
            let faces = if self.octahedral {
                self.geometry
                    .octahedral_gpu_faces(&projected, divisions, lift)
            } else {
                self.geometry
                    .segments(&self.world, divisions)
                    .into_iter()
                    .filter_map(|(i, strokes)| {
                        if strokes.is_empty() {
                            return None;
                        }
                        let n = self.geometry.normals[i].unwrap();
                        let offset = scale(n, lift);
                        Some(GpuFace {
                            first: 0.0,
                            pitch: 0.0,
                            tolerance: 0.0,
                            mode: 2.0,
                            vector: n,
                            strokes: strokes.len(),
                            points: strokes
                                .into_iter()
                                .flatten()
                                .map(|p| (add(p, offset), 0.0))
                                .collect(),
                        })
                    })
                    .collect()
            };
            pack_gpu(faces)
        })?;
        Ok((PyBytes::new(py, &records), faces, max))
    }
}

impl HatchGeometry {
    fn validate_projected(&self, projected: &[P2]) -> PyResult<()> {
        if !self.octahedral
            || projected.len() != self.geometry.vertices.len()
            || projected.iter().flatten().any(|p| !p.is_finite())
        {
            return Err(PyValueError::new_err("invalid projected octahedron"));
        }
        Ok(())
    }
}

fn check_divisions(divisions: usize) -> PyResult<()> {
    if divisions > (isize::MAX as usize - 5) / 2 {
        return Err(PyValueError::new_err("too many hatch divisions"));
    }
    Ok(())
}
