//! The established octahedron rules use triangular fans and three continuous
//! screen-space families around a frontal, unhatched face.
use super::{
    EPSILON, Edge, Geometry, GpuFace, P2, P3, add, edge_owners, equal_fractions, extrema,
    face_edges, farthest_pair, max_by_first, norm, scale, sub,
};
use std::collections::{BTreeSet, VecDeque};

type ScreenStroke = [P2; 2];

struct Family {
    faces: Vec<usize>,
    direction: P2,
    values: Vec<f64>,
    first: f64,
    reference: f64,
    pitch: f64,
}

fn sub2(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

fn length2(a: P2) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

fn direction2(a: P2, b: P2) -> P2 {
    let v = sub2(b, a);
    let length = length2(v);
    if length < EPSILON {
        return [1.0, 0.0];
    }
    let [x, y] = v.map(|d| d / length);
    if x < 0.0 || (x.abs() < EPSILON && y < 0.0) {
        [-x, -y]
    } else {
        [x, y]
    }
}

fn clip_screen(
    face: &[usize],
    projected: &[P2],
    values: &[f64],
    level: f64,
) -> Option<ScreenStroke> {
    let eps = 1e-8;
    let mut hits = Vec::new();
    for [a, b] in face_edges(face) {
        let x = values[a] - level;
        let y = values[b] - level;
        if x.abs() < eps {
            hits.push(projected[a]);
        }
        if x * y < -(eps * eps) {
            let t = x / (x - y);
            hits.push(std::array::from_fn(|i| {
                projected[a][i] + t * (projected[b][i] - projected[a][i])
            }));
        }
    }
    let mut unique = Vec::new();
    for hit in hits {
        if unique
            .iter()
            .all(|&other| length2(sub2(hit, other)) >= 1e-6)
        {
            unique.push(hit);
        }
    }
    farthest_pair(&unique, |a, b| length2(sub2(a, b)))
}

impl Geometry {
    fn octahedral_fans(&self) -> impl Iterator<Item = (usize, [usize; 3])> + '_ {
        let nearest = max_by_first(0..self.vertices.len(), |i| self.vertices[i][2]);
        let adjacent: BTreeSet<_> = self
            .faces
            .iter()
            .filter(|f| f.contains(&nearest))
            .flatten()
            .copied()
            .chain([nearest])
            .collect();
        let mut opposites = (0..6).filter(|i| !adjacent.contains(i));
        let opposite = opposites.next().filter(|_| opposites.next().is_none());
        self.visible.iter().map(move |&i| {
            let face = &self.faces[i];
            let apex = if face.contains(&nearest) {
                nearest
            } else if let Some(other) = opposite.filter(|i| face.contains(i)) {
                other
            } else {
                max_by_first(face.iter().copied(), |j| self.vertices[j][2])
            };
            let [a, b] = face_edges(face).find(|edge| !edge.contains(&apex)).unwrap();
            (i, [apex, a, b])
        })
    }

    fn octahedral_families(
        &self,
        projected: &[P2],
        anchor: usize,
        divisions: usize,
    ) -> Vec<Family> {
        let mut adjacency = vec![BTreeSet::<usize>::new(); self.faces.len()];
        let owners = edge_owners(&self.faces);
        for (_, group) in &owners {
            for &i in group {
                adjacency[i].extend(group.iter().copied().filter(|&j| j != i));
            }
        }
        let visible: BTreeSet<_> = self.visible.iter().copied().collect();
        let mut assignments = vec![None; self.faces.len()];
        let mut references = Vec::<Edge>::new();
        let mut queue = VecDeque::new();

        for edge in face_edges(&self.faces[anchor]) {
            let mut key = edge;
            key.sort_unstable();
            if let Some((_, group)) = owners.iter().find(|(e, _)| *e == key) {
                for &j in group {
                    if j != anchor && visible.contains(&j) && assignments[j].is_none() {
                        assignments[j] = Some(references.len());
                        references.push(edge);
                        queue.push_back(j);
                    }
                }
            }
        }
        let mut members = vec![Vec::new(); references.len()];
        while let Some(i) = queue.pop_front() {
            let family = assignments[i].unwrap();
            members[family].push(i);
            for &j in &adjacency[i] {
                if j != anchor && visible.contains(&j) && assignments[j].is_none() {
                    assignments[j] = Some(family);
                    queue.push_back(j);
                }
            }
        }

        references
            .into_iter()
            .zip(members)
            .filter_map(|([a, b], faces)| {
                let direction = direction2(projected[a], projected[b]);
                let values: Vec<_> = projected
                    .iter()
                    .map(|p| -direction[1] * p[0] + direction[0] * p[1])
                    .collect();
                let relevant = faces
                    .iter()
                    .flat_map(|&i| self.faces[i].iter().map(|&j| values[j]));
                let (low, high) = extrema(relevant);
                let span = high - low;
                if span <= 1e-9 {
                    return None;
                }
                let pitch = span / (divisions as f64 + 1.0);
                let reference = 0.5 * (values[a] + values[b]);
                let first = reference - (divisions as f64 + 2.0) * pitch;
                Some(Family {
                    faces,
                    direction,
                    values,
                    first,
                    reference,
                    pitch,
                })
            })
            .collect()
    }

    pub(super) fn octahedral_screen_strokes(
        &self,
        projected: &[P2],
        divisions: usize,
    ) -> Vec<(usize, Vec<ScreenStroke>)> {
        let Some(anchor) = self.anchor() else {
            return Vec::new();
        };
        if self.normals[anchor].unwrap()[2] < 0.999 {
            let fractions = equal_fractions(divisions);
            return self
                .octahedral_fans()
                .map(|(i, [apex, first, second])| {
                    let origin = projected[apex];
                    let strokes = fractions
                        .iter()
                        .map(|&t| {
                            [first, second].map(|j| {
                                std::array::from_fn(|axis| {
                                    origin[axis] + t * (projected[j][axis] - origin[axis])
                                })
                            })
                        })
                        .collect();
                    (i, strokes)
                })
                .collect();
        }
        let mut strokes = vec![Vec::new(); self.faces.len()];
        for family in self.octahedral_families(projected, anchor, divisions) {
            let limit = divisions as i64 + 2;
            for i in family.faces {
                strokes[i] = (-limit..=limit)
                    .filter_map(|offset| {
                        // Evaluate each level from the shared reference, as in the
                        // screen-space renderer, to preserve its boundary tolerance.
                        let level = family.reference + offset as f64 * family.pitch;
                        clip_screen(&self.faces[i], projected, &family.values, level)
                    })
                    .collect();
            }
        }
        self.visible
            .iter()
            .map(|&i| (i, std::mem::take(&mut strokes[i])))
            .collect()
    }

    pub(super) fn octahedral_gpu_faces(
        &self,
        projected: &[P2],
        divisions: usize,
        lift: f64,
    ) -> Vec<GpuFace> {
        let Some(anchor) = self.anchor() else {
            return Vec::new();
        };
        if self.normals[anchor].unwrap()[2] < 0.999 {
            let pitch = 1.0 / (divisions as f64 + 1.0);
            return self
                .octahedral_fans()
                .filter_map(|(i, [apex, a, b])| {
                    let face = &self.faces[i];
                    let values = face.iter().map(|&j| if j == apex { 0.0 } else { 1.0 });
                    self.octahedral_record(
                        i,
                        values,
                        pitch,
                        pitch,
                        divisions,
                        sub(self.vertices[b], self.vertices[a]),
                        1e-12,
                        0.0,
                        lift,
                    )
                })
                .collect();
        }
        let mut records: Vec<Option<GpuFace>> = self.faces.iter().map(|_| None).collect();
        for family in self.octahedral_families(projected, anchor, divisions) {
            let [x, y] = family.direction;
            for i in family.faces {
                let values = self.faces[i].iter().map(|&j| family.values[j]);
                records[i] = self.octahedral_record(
                    i,
                    values,
                    family.first,
                    family.pitch,
                    2 * divisions + 5,
                    [x, -y, 0.0],
                    1e-8,
                    1.0,
                    lift,
                );
            }
        }
        self.visible
            .iter()
            .filter_map(|&i| records[i].take())
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn octahedral_record(
        &self,
        face: usize,
        values: impl Iterator<Item = f64> + Clone,
        first: f64,
        pitch: f64,
        strokes: usize,
        direction: P3,
        tolerance: f64,
        mode: f32,
        lift: f64,
    ) -> Option<GpuFace> {
        let origin = values.clone().next().unwrap();
        let (low, high) = extrema(values.clone());
        let span = high - low;
        let length = norm(direction);
        if span <= tolerance || strokes == 0 || length <= EPSILON {
            return None;
        }
        let offset = scale(self.normals[face].unwrap(), lift);
        let points = self.faces[face]
            .iter()
            .zip(values)
            .map(|(&j, v)| (add(self.vertices[j], offset), (v - origin) / span))
            .collect();
        Some(GpuFace {
            first: (first - origin) / span,
            pitch: pitch / span,
            tolerance: tolerance / span,
            mode,
            vector: direction.map(|x| x / length),
            strokes,
            points,
        })
    }
}
