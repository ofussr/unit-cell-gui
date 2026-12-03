//! Refittable axis-aligned bounds hierarchy for local 3D scene queries.
use crate::{P3, read_usize};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use std::collections::BTreeSet;
use std::ops::Range;

const LEAF_CAPACITY: usize = 16;

#[derive(Clone, Copy)]
struct Bounds {
    low: P3,
    high: P3,
}

impl Bounds {
    const EMPTY: Self = Self {
        low: [f64::INFINITY; 3],
        high: [f64::NEG_INFINITY; 3],
    };

    fn valid(self) -> bool {
        (0..3).all(|axis| self.low[axis] <= self.high[axis])
    }

    fn intersects(self, other: Self) -> bool {
        (0..3).all(|axis| self.low[axis] <= other.high[axis] && self.high[axis] >= other.low[axis])
    }

    fn union(mut self, other: Self) -> Self {
        for axis in 0..3 {
            self.low[axis] = self.low[axis].min(other.low[axis]);
            self.high[axis] = self.high[axis].max(other.high[axis]);
        }
        self
    }

    fn center(self) -> P3 {
        fn half_finite(value: f64) -> f64 {
            if value.is_finite() { value * 0.5 } else { 0.0 }
        }
        std::array::from_fn(|axis| half_finite(self.low[axis]) + half_finite(self.high[axis]))
    }
}

enum Contents {
    Leaf(Range<usize>),
    Branch([usize; 2]),
}

struct Node {
    bounds: Bounds,
    parent: Option<usize>,
    contents: Contents,
}

#[pyclass(module = "unit_cell_gui._ucg_native")]
pub struct SpatialIndex {
    items: Vec<Bounds>,
    nodes: Vec<Node>,
    order: Vec<usize>,
    leaf_by_id: Vec<usize>,
    #[pyo3(get)]
    last_visited: usize,
}

fn read_bounds(low: &[u8], high: &[u8]) -> PyResult<Vec<Bounds>> {
    const POINT_BYTES: usize = 3 * size_of::<f64>();
    if low.len() != high.len() || low.len() % POINT_BYTES != 0 {
        return Err(PyValueError::new_err("bounds shapes differ"));
    }

    fn point(bytes: &[u8]) -> P3 {
        std::array::from_fn(|axis| {
            let start = axis * size_of::<f64>();
            f64::from_le_bytes(bytes[start..start + size_of::<f64>()].try_into().unwrap())
        })
    }

    Ok(low
        .chunks_exact(POINT_BYTES)
        .zip(high.chunks_exact(POINT_BYTES))
        .map(|(low, high)| Bounds {
            low: point(low),
            high: point(high),
        })
        .collect())
}

impl SpatialIndex {
    pub(crate) fn from_boxes(boxes: impl IntoIterator<Item = (P3, P3)>) -> Self {
        Self::from_bounds(boxes.into_iter().map(|(low, high)| Bounds { low, high }).collect())
    }

    fn from_bounds(items: Vec<Bounds>) -> Self {
        let mut order: Vec<_> = (0..items.len()).collect();
        let mut index = Self {
            leaf_by_id: vec![0; items.len()],
            items,
            nodes: Vec::new(),
            order: Vec::new(),
            last_visited: 0,
        };
        if !order.is_empty() {
            let centers: Vec<_> = index.items.iter().map(|bounds| bounds.center()).collect();
            index.build(&mut order, &centers, 0, None);
        }
        index.order = order;
        index
    }

    fn envelope(&self, ids: &[usize]) -> Bounds {
        ids.iter()
            .map(|&id| self.items[id])
            .filter(|bounds| bounds.valid())
            .fold(Bounds::EMPTY, Bounds::union)
    }

    fn build(
        &mut self,
        ids: &mut [usize],
        centers: &[P3],
        offset: usize,
        parent: Option<usize>,
    ) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            bounds: Bounds::EMPTY,
            parent,
            contents: Contents::Leaf(offset..offset + ids.len()),
        });

        if ids.len() <= LEAF_CAPACITY {
            for &item in ids.iter() {
                self.leaf_by_id[item] = id;
            }
            self.nodes[id].bounds = self.envelope(ids);
            return id;
        }

        let center_bounds = ids.iter().fold(Bounds::EMPTY, |bounds, &item| {
            let center = centers[item];
            bounds.union(Bounds {
                low: center,
                high: center,
            })
        });
        let widths: P3 =
            std::array::from_fn(|axis| center_bounds.high[axis] - center_bounds.low[axis]);
        let mut axis = 0;
        for candidate in 1..3 {
            if widths[candidate] > widths[axis] {
                axis = candidate;
            }
        }
        let middle = ids.len() / 2;
        ids.select_nth_unstable_by(middle, |first, second| {
            centers[*first][axis]
                .total_cmp(&centers[*second][axis])
                .then_with(|| first.cmp(second))
        });
        let (left, right) = ids.split_at_mut(middle);
        let left = self.build(left, centers, offset, Some(id));
        let right = self.build(right, centers, offset + middle, Some(id));
        self.nodes[id].contents = Contents::Branch([left, right]);
        self.nodes[id].bounds = self.nodes[left].bounds.union(self.nodes[right].bounds);
        id
    }

    fn refit(&mut self, ids: Vec<usize>, bounds: Vec<Bounds>) {
        let mut dirty = BTreeSet::new();
        for (id, bounds) in ids.into_iter().zip(bounds) {
            self.items[id] = bounds;
            let mut next = Some(self.leaf_by_id[id]);
            while let Some(node) = next {
                if !dirty.insert(node) {
                    break;
                }
                next = self.nodes[node].parent;
            }
        }
        // The build assigns each parent a smaller index than its children.
        for id in dirty.into_iter().rev() {
            self.nodes[id].bounds = match &self.nodes[id].contents {
                Contents::Leaf(range) => self.envelope(&self.order[range.clone()]),
                Contents::Branch([left, right]) => {
                    self.nodes[*left].bounds.union(self.nodes[*right].bounds)
                }
            };
        }
    }

    fn collect(&mut self, id: usize, query: Bounds, hits: &mut Vec<usize>) {
        self.last_visited += 1;
        let node = &self.nodes[id];
        if !node.bounds.intersects(query) {
            return;
        }
        match &node.contents {
            Contents::Leaf(range) => hits.extend(
                self.order[range.clone()]
                    .iter()
                    .copied()
                    .filter(|&item| self.items[item].valid() && self.items[item].intersects(query)),
            ),
            Contents::Branch([left, right]) => {
                let (left, right) = (*left, *right);
                self.collect(left, query, hits);
                self.collect(right, query, hits);
            }
        }
    }
}

#[pymethods]
impl SpatialIndex {
    #[new]
    fn new(py: Python<'_>, low: &[u8], high: &[u8]) -> PyResult<Self> {
        let bounds = read_bounds(low, high)?;
        Ok(py.detach(|| Self::from_bounds(bounds)))
    }

    fn update(&mut self, py: Python<'_>, ids: &[u8], low: &[u8], high: &[u8]) -> PyResult<()> {
        let ids = read_usize(ids)?;
        let bounds = read_bounds(low, high)?;
        if ids.len() != bounds.len() {
            return Err(PyValueError::new_err("one bound per index is required"));
        }
        if ids.iter().any(|&id| id >= self.items.len()) {
            return Err(PyIndexError::new_err("bound index out of range"));
        }
        py.detach(|| self.refit(ids, bounds));
        Ok(())
    }

    pub(crate) fn query(&mut self, low: P3, high: P3) -> Vec<usize> {
        let mut hits = Vec::new();
        self.last_visited = 0;
        if !self.nodes.is_empty() {
            self.collect(0, Bounds { low, high }, &mut hits);
            hits.sort_unstable();
        }
        hits
    }
}
