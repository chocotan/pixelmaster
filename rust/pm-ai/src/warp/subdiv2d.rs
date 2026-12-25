//! Incremental Delaunay subdivision in full-source pixels. No effect-specific topology.
use anyhow::{bail, ensure, Context, Result};

type Point = [f32; 2];
type Edge = usize;

pub(super) struct Triangulation {
    pub(super) indices: Vec<u16>,
    /// (repeated input, first input), for checking attribute compatibility.
    pub(super) duplicates: Vec<(u16, u16)>,
}

pub(super) fn triangulate_source_px(points: &[Point], size: [u32; 2]) -> Result<Triangulation> {
    ensure!(size[0] > 0 && size[1] > 0, "empty subdivision canvas");
    ensure!(
        (3..=u16::MAX as usize + 1).contains(&points.len()),
        "invalid vertex count {}",
        points.len()
    );
    let mut mesh = Subdiv::new();
    let mut original = Vec::with_capacity(points.len());
    let mut duplicates = Vec::new();
    for (i, &[u, v]) in points.iter().enumerate() {
        let p = [u * size[0] as f32, v * size[1] as f32];
        ensure!(
            p.iter().all(|x| (-100_000.0..100_000.0).contains(x)),
            "source vertex {i} outside Subdiv2D rectangle: {p:?}"
        );
        let id = mesh
            .insert(p)
            .with_context(|| format!("inserting vertex {i} at {p:?}"))?;
        ensure!(id >= 4, "point coincides with virtual vertex");
        if id - 4 == original.len() {
            original.push(i as u16);
        } else {
            duplicates.push((i as u16, original[id - 4]));
        }
    }
    let indices = mesh.triangles(&original)?;
    Ok(Triangulation {
        indices,
        duplicates,
    })
}

pub(super) fn area2(a: Point, b: Point, c: Point) -> f64 {
    let [x, y] = a.map(f64::from);
    (b[0] as f64 - x) * (c[1] as f64 - y) - (b[1] as f64 - y) * (c[0] as f64 - x)
}

// The caller orders a,b,c counterclockwise. A tie retains the existing diagonal.
fn in_circle(a: Point, b: Point, c: Point, p: Point) -> bool {
    let norm2 = |q: Point| {
        let [x, y] = q.map(f64::from);
        x * x + y * y
    };
    let det = norm2(a) * area2(b, c, p) - norm2(b) * area2(a, c, p) + norm2(c) * area2(a, b, p)
        - norm2(p) * area2(a, b, c);
    det > 1.0 / 67_108_864.0 // 2^-26
}

// Low two bits are rotations: 0/2 are primal directions, 1/3 are dual.
fn rot(e: Edge) -> Edge {
    (e & !3) | ((e + 1) & 3)
}
fn sym(e: Edge) -> Edge {
    e ^ 2
}

struct Subdiv {
    next: Vec<Edge>,
    org: Vec<usize>,
    recent: Edge,
    points: Vec<Point>,
}

impl Subdiv {
    fn new() -> Self {
        // Rect(-100000,-100000,200000,200000), super triangle offset 3*max(w,h).
        let mut s = Self {
            next: Vec::new(),
            org: Vec::new(),
            recent: 0,
            points: vec![
                [0.0; 2],
                [500_000.0, -100_000.0],
                [-100_000.0, 500_000.0],
                [-700_000.0, -700_000.0],
            ],
        };
        let a = s.edge(1, 2);
        let b = s.edge(2, 3);
        let c = s.edge(3, 1);
        s.splice(sym(a), b);
        s.splice(sym(b), c);
        s.splice(sym(c), a);
        s
    }

    fn edge(&mut self, a: usize, b: usize) -> Edge {
        let e = self.next.len();
        self.next.extend([e, e + 3, e + 2, e + 1]);
        self.org.extend([a, 0, b, 0]);
        e
    }

    fn dst(&self, e: Edge) -> usize {
        self.org[sym(e)]
    }
    fn prev_org(&self, e: Edge) -> Edge {
        rot(self.next[rot(e)])
    }
    fn next_left(&self, e: Edge) -> Edge {
        rot(self.next[rot(sym(e))])
    }

    fn splice(&mut self, a: Edge, b: Edge) {
        let alpha = rot(self.next[a]);
        let beta = rot(self.next[b]);
        self.next.swap(a, b);
        self.next.swap(alpha, beta);
    }

    fn connect(&mut self, a: Edge, b: Edge) -> Edge {
        let e = self.edge(self.dst(a), self.org[b]);
        self.splice(e, self.next_left(a));
        self.splice(sym(e), b);
        e
    }

    fn detach(&mut self, e: Edge) -> (Edge, Edge) {
        let a = self.prev_org(e);
        let b = self.prev_org(sym(e));
        self.splice(e, a);
        self.splice(sym(e), b);
        (a, b)
    }

    fn flip(&mut self, e: Edge) {
        let (a, b) = self.detach(e);
        self.splice(e, self.next_left(a));
        self.splice(sym(e), self.next_left(b));
        self.org[e] = self.dst(a);
        self.org[sym(e)] = self.dst(b);
    }

    fn side(&self, e: Edge, p: Point) -> f64 {
        area2(self.points[self.org[e]], self.points[self.dst(e)], p)
    }

    // Cross an edge facing away from p until the left face contains it.
    fn locate(&self, p: Point) -> Result<[Edge; 3]> {
        let mut e = self.recent;
        if self.side(e, p) < 0.0 {
            e = sym(e);
        }
        for _ in 0..self.next.len() {
            let b = self.next_left(e);
            let c = self.next_left(b);
            if self.side(b, p) < 0.0 {
                e = sym(b);
            } else if self.side(c, p) < 0.0 {
                e = sym(c);
            } else {
                return Ok([e, b, c]);
            }
        }
        bail!("Subdiv2D point location did not converge")
    }

    fn insert(&mut self, p: Point) -> Result<usize> {
        let face = self.locate(p)?;
        let l1 = |a: Point, b: Point| (a[0] - b[0]).abs() + (a[1] - b[1]).abs();
        for e in face {
            if l1(self.points[self.org[e]], p) < f32::EPSILON {
                return Ok(self.org[e]);
            }
        }
        let on_edge = face.into_iter().find(|&e| {
            let a = self.points[self.org[e]];
            let b = self.points[self.dst(e)];
            l1(a, p) < l1(a, b)
                && l1(b, p) < l1(a, b)
                && self.side(e, p).abs() < f32::EPSILON as f64
        });
        let id = self.points.len();
        self.points.push(p);
        let mut e = face[0];
        let mut base = if let Some(split) = on_edge {
            // Removing the common side leaves a quadrilateral. Reuse its isolated quad-edge.
            e = self.detach(split).0;
            let free = split & !3;
            self.org[free] = self.org[e];
            self.org[sym(free)] = id;
            free
        } else {
            self.edge(self.org[e], id)
        };
        self.recent = e;
        let first = self.org[e];
        self.splice(base, e);
        for _ in 0..if on_edge.is_some() { 3 } else { 2 } {
            base = self.connect(e, sym(base));
            e = self.prev_org(base);
        }
        ensure!(self.dst(e) == first, "open insertion fan");

        // Walk the fan backwards. A flip exposes two more candidate sides.
        for _ in 0..self.next.len() {
            let a = self.org[e];
            let b = self.points[self.dst(self.prev_org(e))];
            let c = self.points[self.dst(e)];
            if self.side(e, b) < 0.0 && in_circle(self.points[a], b, c, p) {
                self.flip(e);
                e = self.prev_org(e);
            } else if a == first {
                return Ok(id);
            } else {
                e = sym(self.next[self.next[e]]);
            }
        }
        bail!("Subdiv2D edge legalization did not converge")
    }

    fn triangles(&self, original: &[u16]) -> Result<Vec<u16>> {
        let mut seen = vec![false; self.next.len()];
        let mut used = vec![false; original.len()];
        let mut indices = Vec::new();
        for a in (0..self.next.len()).step_by(2) {
            if seen[a] {
                continue;
            }
            let b = self.next_left(a);
            let c = self.next_left(b);
            ensure!(self.next_left(c) == a, "non-triangular subdivision face");
            let ids = [a, b, c].map(|e| {
                seen[e] = true;
                self.org[e]
            });
            if ids.iter().any(|&id| id < 4) {
                continue;
            }
            let [p, q, r] = ids.map(|i| self.points[i]);
            ensure!(
                area2(p, q, r) > 0.0,
                "degenerate source triangle {ids:?} at {p:?}, {q:?}, {r:?}"
            );
            for id in ids {
                used[id - 4] = true;
                indices.push(original[id - 4]);
            }
        }
        ensure!(!indices.is_empty(), "no finite source triangles");
        if let Some(i) = used.iter().position(|&v| !v) {
            bail!("source point {} has no finite triangle", original[i]);
        }
        Ok(indices)
    }
}
