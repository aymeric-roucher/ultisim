//! Real part geometry: OBJ / binary STL loading, exact point-triangle and edge-edge distances with
//! gradients, exact signed distance to closed meshes (BVH + angle-weighted pseudo-normals), a sparse
//! narrow-band grid for fast far-field culling, adaptive surface sampling, and body-vs-body contact.

use std::path::Path;

use crate::math::{Mat3, Vec3};

#[derive(Clone, Debug)]
pub struct TriMesh {
    pub verts: Vec<Vec3>,
    pub tris: Vec<[usize; 3]>,
}

impl TriMesh {
    /// Wavefront OBJ: `v x y z` and `f i j k ...` (polygons fan-triangulated, `i/t/n` and negative indices
    /// accepted). Units are whatever the file uses.
    pub fn load_obj(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let mut it = line.split_whitespace();
            match it.next() {
                Some("v") => {
                    let mut c = [0.0; 3];
                    for x in c.iter_mut() {
                        let tok = it.next().ok_or(format!("{}:{}: short vertex", path.display(), ln + 1))?;
                        *x = tok.parse().map_err(|e| format!("{}:{}: {e}", path.display(), ln + 1))?;
                    }
                    verts.push(Vec3(c));
                }
                Some("f") => {
                    let mut idx = Vec::new();
                    for tok in it {
                        let first = tok.split('/').next().unwrap_or("");
                        let i: i64 = first.parse().map_err(|e| format!("{}:{}: {e}", path.display(), ln + 1))?;
                        let i = if i < 0 { verts.len() as i64 + i } else { i - 1 };
                        if i < 0 || i as usize >= verts.len() {
                            return Err(format!("{}:{}: face index out of range", path.display(), ln + 1));
                        }
                        idx.push(i as usize);
                    }
                    if idx.len() < 3 {
                        return Err(format!("{}:{}: face with {} vertices", path.display(), ln + 1, idx.len()));
                    }
                    for k in 1..idx.len() - 1 {
                        tris.push([idx[0], idx[k], idx[k + 1]]);
                    }
                }
                _ => {}
            }
        }
        if tris.is_empty() {
            return Err(format!("{}: no faces", path.display()));
        }
        Ok(Self { verts, tris })
    }

    /// Binary STL, vertices welded where their f32 coordinates are bit-identical.
    pub fn load_stl(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() < 84 {
            return Err(format!("{}: too short for a binary STL", path.display()));
        }
        let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if bytes.len() != 84 + 50 * n {
            return Err(format!("{}: size {} does not match {n} binary STL triangles (ASCII STL is not supported)", path.display(), bytes.len()));
        }
        let mut index: std::collections::HashMap<[u32; 3], usize> = std::collections::HashMap::new();
        let mut verts = Vec::new();
        let mut tris = Vec::with_capacity(n);
        for t in 0..n {
            let base = 84 + 50 * t + 12;
            let mut tri = [0usize; 3];
            for (k, slot) in tri.iter_mut().enumerate() {
                let mut key = [0u32; 3];
                for (c, kc) in key.iter_mut().enumerate() {
                    let o = base + 12 * k + 4 * c;
                    *kc = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                }
                *slot = *index.entry(key).or_insert_with(|| {
                    verts.push(Vec3([f32::from_bits(key[0]) as f64, f32::from_bits(key[1]) as f64, f32::from_bits(key[2]) as f64]));
                    verts.len() - 1
                });
            }
            tris.push(tri);
        }
        Ok(Self { verts, tris })
    }

    /// Remove zero-volume fins: pairs of triangles on the same three vertices with opposite winding (a
    /// decimation artefact; `bolt_m16x50.obj` has two). Returns how many triangles were removed.
    pub fn remove_cancelling_pairs(&mut self) -> usize {
        let canon = |t: [usize; 3]| {
            let mut s = t;
            s.sort_unstable();
            s
        };
        let mut by_set: std::collections::HashMap<[usize; 3], Vec<usize>> = std::collections::HashMap::new();
        for (i, &t) in self.tris.iter().enumerate() {
            by_set.entry(canon(t)).or_default().push(i);
        }
        let mut drop = vec![false; self.tris.len()];
        for ids in by_set.values() {
            if ids.len() == 2 {
                let (a, b) = (self.tris[ids[0]], self.tris[ids[1]]);
                let rot = |t: [usize; 3], k: usize| [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
                let same_winding = (0..3).any(|k| rot(a, k) == b);
                if !same_winding {
                    drop[ids[0]] = true;
                    drop[ids[1]] = true;
                }
            }
        }
        let before = self.tris.len();
        let mut i = 0;
        self.tris.retain(|_| {
            i += 1;
            !drop[i - 1]
        });
        before - self.tris.len()
    }

    /// Vertices mapped to rot * (scale * v) + trans.
    pub fn transformed(&self, scale: f64, rot: Mat3, trans: Vec3) -> Self {
        Self {
            verts: self.verts.iter().map(|&v| rot.mul_vec(v * scale) + trans).collect(),
            tris: self.tris.clone(),
        }
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut hi = -lo;
        for v in &self.verts {
            for k in 0..3 {
                lo.0[k] = lo.0[k].min(v.0[k]);
                hi.0[k] = hi.0[k].max(v.0[k]);
            }
        }
        (lo, hi)
    }

    /// Err unless every directed edge has exactly one opposite twin (closed, 2-manifold, consistently
    /// wound), no triangle has zero area, and the enclosed volume is positive (outward normals).
    pub fn check_closed_oriented(&self) -> Result<(), String> {
        let mut edges: std::collections::HashMap<(usize, usize), u32> = std::collections::HashMap::new();
        for (ti, t) in self.tris.iter().enumerate() {
            let area2 = (self.verts[t[1]] - self.verts[t[0]]).cross(self.verts[t[2]] - self.verts[t[0]]).norm();
            if area2 <= 0.0 {
                return Err(format!("triangle {ti} has zero area"));
            }
            for k in 0..3 {
                *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        for (&(i, j), &c) in &edges {
            if c != 1 || edges.get(&(j, i)) != Some(&1) {
                return Err(format!("edge ({i}, {j}) used {c} times, reverse {:?}: not closed and consistently wound", edges.get(&(j, i))));
            }
        }
        let vol = self.mass_properties(1.0).volume;
        if vol <= 0.0 {
            return Err(format!("enclosed volume {vol} is not positive: normals point inward"));
        }
        Ok(())
    }

    /// Exact polyhedral mass properties (signed tetrahedra from the origin) for uniform density.
    pub fn mass_properties(&self, density: f64) -> MassProperties {
        let mut vol = 0.0;
        let mut first = Vec3::ZERO;
        let mut second = Mat3::ZERO;
        for t in &self.tris {
            let (a, b, c) = (self.verts[t[0]], self.verts[t[1]], self.verts[t[2]]);
            let v6 = a.dot(b.cross(c));
            vol += v6 / 6.0;
            let s = a + b + c;
            first += s * (v6 / 24.0);
            let outer = Mat3::outer(a, a) + Mat3::outer(b, b) + Mat3::outer(c, c) + Mat3::outer(s, s);
            second.add_scaled(outer, v6 / 120.0);
        }
        let com = first * (1.0 / vol);
        let s_com = (second - Mat3::outer(com, com) * vol) * density;
        let tr = s_com.0[0][0] + s_com.0[1][1] + s_com.0[2][2];
        MassProperties {
            volume: vol,
            mass: vol * density,
            com,
            second_moment_com: s_com,
            inertia_com: Mat3::IDENTITY * tr - s_com,
        }
    }
}

/// Uniform-density mass properties. `second_moment_com` = integral of rho (x - com)(x - com)^T dV, which is
/// what the Affine Body mass matrix needs (its diagonal is `AffineBody::second_moments` in the body frame);
/// `inertia_com` is the usual rigid inertia tensor.
#[derive(Clone, Copy, Debug)]
pub struct MassProperties {
    pub volume: f64,
    pub mass: f64,
    pub com: Vec3,
    pub second_moment_com: Mat3,
    pub inertia_com: Mat3,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    lo: Vec3,
    hi: Vec3,
    /// Leaf: triangles order[start..start + count]. Inner (count == 0): left child is the next node.
    start: usize,
    count: usize,
    right: usize,
}

#[inline]
fn box_dist2(p: Vec3, lo: Vec3, hi: Vec3) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let e = (lo.0[k] - p.0[k]).max(0.0).max(p.0[k] - hi.0[k]);
        d2 += e * e;
    }
    d2
}

const BRICK: usize = 8;
const BRICK_NODES: usize = (BRICK + 1) * (BRICK + 1) * (BRICK + 1);

/// Signed distance to a closed, consistently wound triangle mesh (positive outside, negative inside).
///
/// `exact` is the true Euclidean distance (BVH nearest triangle) with the sign from angle-weighted
/// pseudo-normals (Baerentzen and Aanaes 2005), correct for any closed oriented mesh. A sparse brick grid
/// of exact node values (cell `h`, bricks of 8^3 cells kept only near the surface) gives O(1) answers away
/// from the surface. `signed_distance_and_normal` returns the exact value whenever |d| < `exact_band`
/// (guaranteed: the trilinear error is at most sqrt(3) h), the trilinear value elsewhere in the kept
/// bricks, and a same-sign lower bound of magnitude >= `exact_band` beyond them.
pub struct MeshSdf {
    pub mesh: TriMesh,
    face_n: Vec<Vec3>,
    vert_n: Vec<Vec3>,
    edge_n: Vec<[Vec3; 3]>,
    nodes: Vec<BvhNode>,
    order: Vec<usize>,
    h: f64,
    band: f64,
    lo: Vec3,
    hi: Vec3,
    grid_lo: Vec3,
    nb: [usize; 3],
    brick_center_d: Vec<f32>,
    bricks: Vec<Option<Box<[f32; BRICK_NODES]>>>,
}

impl std::fmt::Debug for MeshSdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kept = self.bricks.iter().filter(|b| b.is_some()).count();
        write!(f, "MeshSdf {{ tris: {}, h: {}, exact_band: {}, bricks kept: {kept}/{} }}", self.mesh.tris.len(), self.h, self.band, self.bricks.len())
    }
}

impl MeshSdf {
    /// Build the field. `h`: grid cell size, `exact_band`: distance below which queries are exact (set it
    /// to at least the barrier activation distance d_hat). Errors if the mesh is not closed and oriented.
    pub fn new(mesh: TriMesh, h: f64, exact_band: f64) -> Result<Self, String> {
        mesh.check_closed_oriented()?;
        if !(h > 0.0 && exact_band > 0.0) {
            return Err(format!("MeshSdf: h {h} and exact_band {exact_band} must be positive"));
        }
        let nt = mesh.tris.len();
        let mut face_n = Vec::with_capacity(nt);
        let mut vert_n = vec![Vec3::ZERO; mesh.verts.len()];
        let mut edge_sum: std::collections::HashMap<(usize, usize), Vec3> = std::collections::HashMap::new();
        for t in &mesh.tris {
            let p = [mesh.verts[t[0]], mesh.verts[t[1]], mesh.verts[t[2]]];
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalized();
            face_n.push(n);
            for k in 0..3 {
                let e1 = (p[(k + 1) % 3] - p[k]).normalized();
                let e2 = (p[(k + 2) % 3] - p[k]).normalized();
                vert_n[t[k]] += n * e1.dot(e2).clamp(-1.0, 1.0).acos();
                let key = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                *edge_sum.entry(key).or_insert(Vec3::ZERO) += n;
            }
        }
        let edge_n = mesh
            .tris
            .iter()
            .map(|t| {
                let mut e = [Vec3::ZERO; 3];
                for k in 0..3 {
                    e[k] = edge_sum[&(t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]))];
                }
                e
            })
            .collect();

        // Bounding volume hierarchy over triangles (median split on the longest centroid axis).
        let tri_lo_hi: Vec<(Vec3, Vec3)> = mesh
            .tris
            .iter()
            .map(|t| {
                let mut lo = mesh.verts[t[0]];
                let mut hi = lo;
                for &i in &t[1..] {
                    for k in 0..3 {
                        lo.0[k] = lo.0[k].min(mesh.verts[i].0[k]);
                        hi.0[k] = hi.0[k].max(mesh.verts[i].0[k]);
                    }
                }
                (lo, hi)
            })
            .collect();
        let mut order: Vec<usize> = (0..nt).collect();
        let mut nodes = Vec::with_capacity(2 * nt / 2 + 1);
        fn build(nodes: &mut Vec<BvhNode>, order: &mut [usize], start: usize, bb: &[(Vec3, Vec3)]) -> usize {
            let mut lo = bb[order[0]].0;
            let mut hi = bb[order[0]].1;
            let mut clo = lo;
            let mut chi = lo;
            for (n, &i) in order.iter().enumerate() {
                let c = (bb[i].0 + bb[i].1) * 0.5;
                for k in 0..3 {
                    lo.0[k] = lo.0[k].min(bb[i].0 .0[k]);
                    hi.0[k] = hi.0[k].max(bb[i].1 .0[k]);
                    if n == 0 {
                        clo.0[k] = c.0[k];
                        chi.0[k] = c.0[k];
                    }
                    clo.0[k] = clo.0[k].min(c.0[k]);
                    chi.0[k] = chi.0[k].max(c.0[k]);
                }
            }
            let id = nodes.len();
            nodes.push(BvhNode { lo, hi, start, count: order.len(), right: 0 });
            if order.len() <= 4 {
                return id;
            }
            let ext = chi - clo;
            let axis = if ext.0[0] >= ext.0[1] && ext.0[0] >= ext.0[2] { 0 } else if ext.0[1] >= ext.0[2] { 1 } else { 2 };
            let mid = order.len() / 2;
            order.select_nth_unstable_by(mid, |&a, &b| {
                let ca = bb[a].0 .0[axis] + bb[a].1 .0[axis];
                let cb = bb[b].0 .0[axis] + bb[b].1 .0[axis];
                ca.partial_cmp(&cb).unwrap()
            });
            let (l, r) = order.split_at_mut(mid);
            nodes[id].count = 0;
            build(nodes, l, start, bb);
            let right = build(nodes, r, start + mid, bb);
            nodes[id].right = right;
            id
        }
        build(&mut nodes, &mut order, 0, &tri_lo_hi);

        let (lo, hi) = mesh.bounds();
        let mut sdf = Self {
            mesh,
            face_n,
            vert_n,
            edge_n,
            nodes,
            order,
            h,
            band: exact_band,
            lo,
            hi,
            grid_lo: Vec3::ZERO,
            nb: [0; 3],
            brick_center_d: Vec::new(),
            bricks: Vec::new(),
        };

        // Sparse brick grid: exact value at every brick centre, full node values only near the surface.
        let brick_len = BRICK as f64 * h;
        let half_diag = 0.5 * 3f64.sqrt() * brick_len;
        let margin = exact_band + half_diag;
        let grid_lo = lo - Vec3::new(margin, margin, margin);
        let mut nb = [0usize; 3];
        for k in 0..3 {
            nb[k] = ((hi.0[k] - lo.0[k] + 2.0 * margin) / brick_len).ceil() as usize;
        }
        let n_bricks = nb[0] * nb[1] * nb[2];
        let center = |b: usize| -> Vec3 {
            let (i, j, k) = (b / (nb[1] * nb[2]), (b / nb[2]) % nb[1], b % nb[2]);
            grid_lo + Vec3::new((i as f64 + 0.5) * brick_len, (j as f64 + 0.5) * brick_len, (k as f64 + 0.5) * brick_len)
        };
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let sref = &sdf;
        let centre_d: Vec<f32> = std::thread::scope(|scope| {
            let chunk = n_bricks.div_ceil(threads);
            let handles: Vec<_> = (0..threads)
                .map(|t| scope.spawn(move || (t * chunk..((t + 1) * chunk).min(n_bricks)).map(|b| sref.exact(center(b)).0 as f32).collect::<Vec<f32>>()))
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let near: Vec<usize> = (0..n_bricks).filter(|&b| (centre_d[b].abs() as f64) < exact_band + half_diag).collect();
        let filled: Vec<(usize, Box<[f32; BRICK_NODES]>)> = std::thread::scope(|scope| {
            let chunk = near.len().div_ceil(threads).max(1);
            let handles: Vec<_> = near
                .chunks(chunk)
                .map(|part| {
                    scope.spawn(move || {
                        part.iter()
                            .map(|&b| {
                                let o = center(b) - Vec3::new(0.5 * brick_len, 0.5 * brick_len, 0.5 * brick_len);
                                let mut vals = Box::new([0f32; BRICK_NODES]);
                                for i in 0..=BRICK {
                                    for j in 0..=BRICK {
                                        for k in 0..=BRICK {
                                            let p = o + Vec3::new(i as f64 * h, j as f64 * h, k as f64 * h);
                                            vals[(i * (BRICK + 1) + j) * (BRICK + 1) + k] = sref.exact(p).0 as f32;
                                        }
                                    }
                                }
                                (b, vals)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let mut bricks: Vec<Option<Box<[f32; BRICK_NODES]>>> = (0..n_bricks).map(|_| None).collect();
        for (b, v) in filled {
            bricks[b] = Some(v);
        }
        sdf.grid_lo = grid_lo;
        sdf.nb = nb;
        sdf.brick_center_d = centre_d;
        sdf.bricks = bricks;
        Ok(sdf)
    }

    pub fn grid_cell(&self) -> f64 {
        self.h
    }

    pub fn exact_band(&self) -> f64 {
        self.band
    }

    /// Nearest triangle: (squared distance, triangle index, barycentric weights, closest feature).
    pub fn nearest_triangle(&self, p: Vec3) -> (f64, usize, [f64; 3], TriFeature) {
        let mut best = (f64::INFINITY, usize::MAX, [0.0; 3], TriFeature::Face);
        let mut stack = [0usize; 64];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if box_dist2(p, node.lo, node.hi) >= best.0 {
                continue;
            }
            if node.count > 0 {
                for &ti in &self.order[node.start..node.start + node.count] {
                    let t = self.mesh.tris[ti];
                    let (a, b, c) = (self.mesh.verts[t[0]], self.mesh.verts[t[1]], self.mesh.verts[t[2]]);
                    let (w, feat) = closest_point_triangle(p, a, b, c);
                    let d2 = (p - (a * w[0] + b * w[1] + c * w[2])).norm_sq();
                    if d2 < best.0 {
                        best = (d2, ti, w, feat);
                    }
                }
            } else {
                let l = stack[sp] + 1;
                let r = node.right;
                let dl = box_dist2(p, self.nodes[l].lo, self.nodes[l].hi);
                let dr = box_dist2(p, self.nodes[r].lo, self.nodes[r].hi);
                let (near, far) = if dl <= dr { (l, r) } else { (r, l) };
                stack[sp] = far;
                stack[sp + 1] = near;
                sp += 2;
            }
        }
        best
    }

    /// Exact signed distance and its gradient (unit outward normal).
    pub fn exact(&self, p: Vec3) -> (f64, Vec3) {
        let (d2, ti, w, feat) = self.nearest_triangle(p);
        let t = self.mesh.tris[ti];
        let c = self.mesh.verts[t[0]] * w[0] + self.mesh.verts[t[1]] * w[1] + self.mesh.verts[t[2]] * w[2];
        let pseudo = match feat {
            TriFeature::Face => self.face_n[ti],
            TriFeature::Vertex(k) => self.vert_n[t[k]],
            TriFeature::Edge(k) => self.edge_n[ti][k],
        };
        let r = p - c;
        let sign = if r.dot(pseudo) >= 0.0 { 1.0 } else { -1.0 };
        let d = d2.sqrt();
        let n = if d > 1e-15 { r * (sign / d) } else { pseudo.normalized() };
        (sign * d, n)
    }

    /// Grid-only value: (value, normalised gradient, inside a kept brick). In kept bricks the trilinear value
    /// is within sqrt(3) h of the exact one; elsewhere it is a same-sign lower bound with |value| >= exact_band.
    pub fn grid_value(&self, p: Vec3) -> (f64, Vec3, bool) {
        let brick_len = BRICK as f64 * self.h;
        let rel = p - self.grid_lo;
        let mut bi = [0usize; 3];
        for k in 0..3 {
            let f = (rel.0[k] / brick_len).floor();
            if f < 0.0 || f >= self.nb[k] as f64 {
                // Outside the grid: distance to the mesh bounding box is a lower bound, and is >= the margin.
                let mut q = p;
                for a in 0..3 {
                    q.0[a] = q.0[a].clamp(self.lo.0[a], self.hi.0[a]);
                }
                let d = (p - q).norm();
                return (d, (p - q).normalized(), false);
            }
            bi[k] = f as usize;
        }
        let b = (bi[0] * self.nb[1] + bi[1]) * self.nb[2] + bi[2];
        let o = self.grid_lo + Vec3::new(bi[0] as f64 * brick_len, bi[1] as f64 * brick_len, bi[2] as f64 * brick_len);
        match &self.bricks[b] {
            None => {
                let c = o + Vec3::new(0.5 * brick_len, 0.5 * brick_len, 0.5 * brick_len);
                let dc = self.brick_center_d[b] as f64;
                let sign = dc.signum();
                let mag = (dc.abs() - (p - c).norm()).max(self.band);
                (sign * mag, (p - c).normalized() * sign, false)
            }
            Some(vals) => {
                let mut cell = [0usize; 3];
                let mut f = [0.0; 3];
                for k in 0..3 {
                    let t = ((p.0[k] - o.0[k]) / self.h).clamp(0.0, BRICK as f64);
                    let c = (t.floor() as usize).min(BRICK - 1);
                    cell[k] = c;
                    f[k] = t - c as f64;
                }
                let at = |i: usize, j: usize, k: usize| vals[((cell[0] + i) * (BRICK + 1) + cell[1] + j) * (BRICK + 1) + cell[2] + k] as f64;
                let mut v = 0.0;
                let mut g = Vec3::ZERO;
                for i in 0..2 {
                    for j in 0..2 {
                        for k in 0..2 {
                            let val = at(i, j, k);
                            let wx = if i == 1 { f[0] } else { 1.0 - f[0] };
                            let wy = if j == 1 { f[1] } else { 1.0 - f[1] };
                            let wz = if k == 1 { f[2] } else { 1.0 - f[2] };
                            let sx = if i == 1 { 1.0 } else { -1.0 };
                            let sy = if j == 1 { 1.0 } else { -1.0 };
                            let sz = if k == 1 { 1.0 } else { -1.0 };
                            v += val * wx * wy * wz;
                            g += Vec3::new(sx * wy * wz, sy * wx * wz, sz * wx * wy) * val;
                        }
                    }
                }
                (v, (g * (1.0 / self.h)).normalized(), true)
            }
        }
    }

    /// Contact query: exact signed distance and outward normal when |d| < exact_band; beyond, a same-sign
    /// lower bound of |d| (trilinear value shrunk by its error bound sqrt(3) h), which continuous collision
    /// (conservative advancement) needs.
    pub fn signed_distance_and_normal(&self, p: Vec3) -> (f64, Vec3) {
        let err = 3f64.sqrt() * self.h;
        let (g, n, in_band) = self.grid_value(p);
        if !in_band {
            (g, n)
        } else if g.abs() < self.band + err {
            self.exact(p)
        } else {
            (g - err * g.signum(), n)
        }
    }
}

/// A mesh field as a World contact shape (body-local frame for bodies and kinematics, world for statics).
impl crate::world::Sdf for MeshSdf {
    fn sdf(&self, p: Vec3) -> (f64, Vec3) {
        self.signed_distance_and_normal(p)
    }
}

/// Closest feature of a triangle (a, b, c): vertex k, edge k (from vertex k to k+1 mod 3), or interior.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TriFeature {
    Vertex(usize),
    Edge(usize),
    Face,
}

/// Barycentric coordinates of the point of triangle (a, b, c) closest to p, and the feature it lies on
/// (Ericson, Real-Time Collision Detection, 5.1.5). Panics on a zero-area triangle in the face region.
pub fn closest_point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> ([f64; 3], TriFeature) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], TriFeature::Vertex(0));
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], TriFeature::Vertex(1));
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([1.0 - v, v, 0.0], TriFeature::Edge(0));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], TriFeature::Vertex(2));
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([1.0 - w, 0.0, w], TriFeature::Edge(2));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([0.0, 1.0 - w, w], TriFeature::Edge(1));
    }
    let sum = va + vb + vc;
    assert!(sum > 0.0, "closest_point_triangle: degenerate triangle {a:?} {b:?} {c:?}");
    let v = vb / sum;
    let w = vc / sum;
    ([1.0 - v - w, v, w], TriFeature::Face)
}

/// Squared point-triangle distance and its gradient wrt (p, a, b, c). By Danskin's theorem the gradient
/// of the minimum over the triangle is the gradient at the minimiser: 2 r for p and -2 w_k r for vertex k,
/// with r = p - closest point. This is what an IPC barrier b(d^2) needs; it is exact wherever the closest
/// point is unique.
pub fn point_triangle_dist2_grad(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f64, [Vec3; 4]) {
    let (w, _) = closest_point_triangle(p, a, b, c);
    let r = p - (a * w[0] + b * w[1] + c * w[2]);
    (r.norm_sq(), [r * 2.0, r * (-2.0 * w[0]), r * (-2.0 * w[1]), r * (-2.0 * w[2])])
}

/// Closest parameters (s, t) in [0, 1]^2 between segments a0-a1 and b0-b1 (Ericson 5.1.9).
pub fn closest_params_segment_segment(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> (f64, f64) {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let aa = d1.norm_sq();
    let ee = d2.norm_sq();
    let ff = d2.dot(r);
    assert!(aa > 0.0 && ee > 0.0, "closest_params_segment_segment: zero-length segment");
    let cc = d1.dot(r);
    let bb = d1.dot(d2);
    let denom = aa * ee - bb * bb;
    let mut s = if denom > 1e-14 * aa * ee { ((bb * ff - cc * ee) / denom).clamp(0.0, 1.0) } else { 0.0 };
    let mut t = (bb * s + ff) / ee;
    if t < 0.0 {
        t = 0.0;
        s = (-cc / aa).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((bb - cc) / aa).clamp(0.0, 1.0);
    }
    (s, t)
}

/// Squared segment-segment distance and its gradient wrt (a0, a1, b0, b1), from the minimiser (Danskin).
/// Exact wherever the closest pair is unique (not for exactly parallel overlapping segments, which IPC
/// handles with its edge mollifier).
pub fn edge_edge_dist2_grad(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> (f64, [Vec3; 4]) {
    let (s, t) = closest_params_segment_segment(a0, a1, b0, b1);
    let r = (a0 + (a1 - a0) * s) - (b0 + (b1 - b0) * t);
    (
        r.norm_sq(),
        [r * (2.0 * (1.0 - s)), r * (2.0 * s), r * (-2.0 * (1.0 - t)), r * (-2.0 * t)],
    )
}

/// Adaptive surface samples (body-frame points): every feature edge (dihedral angle above
/// `feature_angle_deg`: hex corners, chamfer rims, thread crests and roots) sampled at `edge_spacing`, faces
/// on a barycentric lattice at `spacing`, then thinned so no two samples are closer than edge_spacing / 2
/// (feature samples kept first). Every surface point is within spacing + edge_spacing / 2 of a sample.
pub fn sample_surface(mesh: &TriMesh, spacing: f64, edge_spacing: f64, feature_angle_deg: f64) -> Vec<Vec3> {
    assert!(spacing > 0.0 && edge_spacing > 0.0, "sample_surface: spacings must be positive");
    let mut candidates = feature_edge_points(mesh, edge_spacing, feature_angle_deg);
    for t in &mesh.tris {
        let (a, b, c) = (mesh.verts[t[0]], mesh.verts[t[1]], mesh.verts[t[2]]);
        let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm());
        let n = (longest / spacing).ceil().max(1.0) as usize;
        for i in 0..=n {
            for j in 0..=n - i {
                candidates.push(a + (b - a) * (i as f64 / n as f64) + (c - a) * (j as f64 / n as f64));
            }
        }
    }
    thin_samples(candidates, 0.5 * edge_spacing)
}

/// Samples on the feature edges only (dihedral angle above `feature_angle_deg`), at `edge_spacing`: the
/// sharp edges of static geometry, used against a part's field so an edge cannot poke between part samples.
pub fn feature_edge_samples(mesh: &TriMesh, edge_spacing: f64, feature_angle_deg: f64) -> Vec<Vec3> {
    assert!(edge_spacing > 0.0, "feature_edge_samples: spacing must be positive");
    thin_samples(feature_edge_points(mesh, edge_spacing, feature_angle_deg), 0.5 * edge_spacing)
}

fn feature_edge_points(mesh: &TriMesh, edge_spacing: f64, feature_angle_deg: f64) -> Vec<Vec3> {
    let normal = |t: &[usize; 3]| (mesh.verts[t[1]] - mesh.verts[t[0]]).cross(mesh.verts[t[2]] - mesh.verts[t[0]]).normalized();
    let mut edge_faces: std::collections::HashMap<(usize, usize), Vec<usize>> = std::collections::HashMap::new();
    for (ti, t) in mesh.tris.iter().enumerate() {
        for k in 0..3 {
            let (i, j) = (t[k], t[(k + 1) % 3]);
            edge_faces.entry((i.min(j), i.max(j))).or_default().push(ti);
        }
    }
    let cos_feat = feature_angle_deg.to_radians().cos();
    let mut candidates = Vec::new();
    let mut feature_edges: Vec<(usize, usize)> = edge_faces
        .iter()
        .filter(|(_, f)| f.len() != 2 || normal(&mesh.tris[f[0]]).dot(normal(&mesh.tris[f[1]])) < cos_feat)
        .map(|(&e, _)| e)
        .collect();
    feature_edges.sort_unstable();
    for &(i, j) in &feature_edges {
        let (a, b) = (mesh.verts[i], mesh.verts[j]);
        let n = ((b - a).norm() / edge_spacing).ceil().max(1.0) as usize;
        for k in 0..=n {
            candidates.push(a + (b - a) * (k as f64 / n as f64));
        }
    }
    candidates
}

/// Thin with a hash grid of cell r: keep a candidate only if no kept sample is within r (earlier kept first).
fn thin_samples(candidates: Vec<Vec3>, r: f64) -> Vec<Vec3> {
    let key = |p: Vec3| [(p.0[0] / r).floor() as i64, (p.0[1] / r).floor() as i64, (p.0[2] / r).floor() as i64];
    let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> = std::collections::HashMap::new();
    let mut kept: Vec<Vec3> = Vec::new();
    for p in candidates {
        let k = key(p);
        let mut clash = false;
        'outer: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(ids) = grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        if ids.iter().any(|&i| (kept[i] - p).norm() < r) {
                            clash = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if !clash {
            grid.entry(k).or_default().push(kept.len());
            kept.push(p);
        }
    }
    kept
}

/// One sample of body A within `d_max` of body B's surface. `d` is the signed distance of the sample in
/// B's rest frame (equal to the world distance while B's affine matrix is a rotation). `grad_a`, `grad_b`:
/// exact gradients of `d` wrt the 12 ABD coordinates of A and of B (layout of `AffineBody::q`).
#[derive(Clone, Copy, Debug)]
pub struct BodyContact {
    pub sample: usize,
    pub d: f64,
    pub normal: Vec3,
    pub grad_a: [f64; 12],
    pub grad_b: [f64; 12],
}

/// Samples of A (body-frame `samples_a`, pose `q_a`) against the field of B (pose `q_b`). Call it both ways
/// (A's samples vs B's field and B's samples vs A's field) for symmetric mesh-mesh contact.
pub fn body_mesh_contacts(samples_a: &[Vec3], q_a: &[f64; 12], sdf_b: &MeshSdf, q_b: &[f64; 12], d_max: f64) -> Vec<BodyContact> {
    use crate::abd::AffineBody;
    let a_b = AffineBody::mat_a(q_b);
    let a_b_inv = a_b.inv();
    let a_b_inv_t = a_b_inv.transpose();
    let p_b = AffineBody::pos(q_b);
    let mut out = Vec::new();
    for (i, &xa) in samples_a.iter().enumerate() {
        let x = AffineBody::world_point(q_a, xa);
        // y = A_b^-1 (x - p_b): sample in B's rest frame; d = phi_B(y).
        let y = a_b_inv.mul_vec(x - p_b);
        let (d, grad_phi) = sdf_b.signed_distance_and_normal(y);
        if d >= d_max {
            continue;
        }
        // dd/dx = A_b^-T grad_phi; dd/dp_b = -that; dd/dA_b[:, k] = -(A_b^-T grad_phi) y_k.
        let n = a_b_inv_t.mul_vec(grad_phi);
        let mut grad_a = [0.0; 12];
        let mut grad_b = [0.0; 12];
        let ja = [1.0, xa.0[0], xa.0[1], xa.0[2]];
        let jb = [1.0, y.0[0], y.0[1], y.0[2]];
        for blk in 0..4 {
            for ax in 0..3 {
                grad_a[3 * blk + ax] = ja[blk] * n.0[ax];
                grad_b[3 * blk + ax] = -jb[blk] * n.0[ax];
            }
        }
        out.push(BodyContact { sample: i, d, normal: n.normalized(), grad_a, grad_b });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn vec(&mut self, s: f64) -> Vec3 {
            Vec3::new(s * (2.0 * self.next() - 1.0), s * (2.0 * self.next() - 1.0), s * (2.0 * self.next() - 1.0))
        }
    }

    fn fd_grad4(f: &dyn Fn([Vec3; 4]) -> f64, x: [Vec3; 4]) -> [Vec3; 4] {
        let eps = 1e-7;
        let mut g = [Vec3::ZERO; 4];
        for i in 0..4 {
            for k in 0..3 {
                let mut xp = x;
                let mut xm = x;
                xp[i].0[k] += eps;
                xm[i].0[k] -= eps;
                g[i].0[k] = (f(xp) - f(xm)) / (2.0 * eps);
            }
        }
        g
    }

    /// Exact primitives vs brute-force minimisation over a dense parameter grid, and gradients vs central
    /// finite differences, on random configurations (point-triangle, then edge-edge).
    #[test]
    fn primitives_match_brute_force_and_finite_differences() {
        let mut rng = Lcg(7);
        let n = 120;
        for case in 0..400 {
            let x = [rng.vec(1.0), rng.vec(1.0), rng.vec(1.0), rng.vec(1.0)];
            let edge_edge = case % 2 == 1;
            let f = |y: [Vec3; 4]| {
                if edge_edge {
                    edge_edge_dist2_grad(y[0], y[1], y[2], y[3]).0
                } else {
                    point_triangle_dist2_grad(y[0], y[1], y[2], y[3]).0
                }
            };
            let (d2, g) = if edge_edge {
                edge_edge_dist2_grad(x[0], x[1], x[2], x[3])
            } else {
                point_triangle_dist2_grad(x[0], x[1], x[2], x[3])
            };
            let mut brute = f64::INFINITY;
            for i in 0..=n {
                for j in 0..=n {
                    let (s, t) = (i as f64 / n as f64, j as f64 / n as f64);
                    let q = if edge_edge {
                        (x[0] + (x[1] - x[0]) * s) - (x[2] + (x[3] - x[2]) * t)
                    } else {
                        if s + t > 1.0 {
                            continue;
                        }
                        x[0] - (x[1] + (x[2] - x[1]) * s + (x[3] - x[1]) * t)
                    };
                    brute = brute.min(q.norm_sq());
                }
            }
            let (d, b) = (d2.sqrt(), brute.sqrt());
            assert!(d <= b + 1e-12, "case {case}: exact {d} above brute force {b}");
            assert!(b - d < 0.03, "case {case}: exact {d} far below brute force {b}");
            let gfd = fd_grad4(&f, x);
            for i in 0..4 {
                let err = (g[i] - gfd[i]).norm();
                assert!(err < 1e-5 * (1.0 + g[i].norm()), "case {case} grad {i}: {:?} vs fd {:?}", g[i], gfd[i]);
            }
        }
    }

    pub(crate) fn asset(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rc").join(name)
    }

    /// Bolt and nut in metres, fixture STL in millimetres scaled to metres.
    pub(crate) fn load_asset_mesh(name: &str) -> TriMesh {
        let path = asset(name);
        if name.ends_with(".stl") {
            TriMesh::load_stl(&path).unwrap().transformed(1e-3, Mat3::IDENTITY, Vec3::ZERO)
        } else {
            let mut m = TriMesh::load_obj(&path).unwrap();
            m.remove_cancelling_pairs();
            m
        }
    }

    fn brute_force_distance(m: &TriMesh, p: Vec3) -> f64 {
        m.tris
            .iter()
            .map(|t| point_triangle_dist2_grad(p, m.verts[t[0]], m.verts[t[1]], m.verts[t[2]]).0)
            .fold(f64::INFINITY, f64::min)
            .sqrt()
    }

    /// Generalised winding number (sum of signed solid angles / 4 pi, Van Oosterom-Strackee): 1 inside, 0 outside.
    fn winding_number(m: &TriMesh, p: Vec3) -> f64 {
        let mut w = 0.0;
        for t in &m.tris {
            let a = m.verts[t[0]] - p;
            let b = m.verts[t[1]] - p;
            let c = m.verts[t[2]] - p;
            let (la, lb, lc) = (a.norm(), b.norm(), c.norm());
            let num = a.dot(b.cross(c));
            let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
            w += 2.0 * num.atan2(den);
        }
        w / (4.0 * std::f64::consts::PI)
    }

    fn random_query_points(m: &TriMesh, rng: &mut Lcg, n: usize, near: f64) -> Vec<Vec3> {
        let (mut lo, mut hi) = (Vec3::new(1e9, 1e9, 1e9), Vec3::new(-1e9, -1e9, -1e9));
        for v in &m.verts {
            for k in 0..3 {
                lo.0[k] = lo.0[k].min(v.0[k]);
                hi.0[k] = hi.0[k].max(v.0[k]);
            }
        }
        let mut pts = Vec::new();
        for i in 0..n {
            if i % 2 == 0 {
                let mut p = Vec3::ZERO;
                for k in 0..3 {
                    let pad = 0.1 * (hi.0[k] - lo.0[k]);
                    p.0[k] = lo.0[k] - pad + (hi.0[k] - lo.0[k] + 2.0 * pad) * rng.next();
                }
                pts.push(p);
            } else {
                let t = m.tris[(rng.next() * m.tris.len() as f64) as usize % m.tris.len()];
                let (u, v) = (rng.next(), rng.next());
                let (u, v) = if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
                let on = m.verts[t[0]] + (m.verts[t[1]] - m.verts[t[0]]) * u + (m.verts[t[2]] - m.verts[t[0]]) * v;
                pts.push(on + rng.vec(near));
            }
        }
        pts
    }

    /// Exact SDF of the real assets vs brute force over all triangles; sign vs winding number; gradient vs
    /// finite differences; and the sparse grid: hybrid query equals the exact one inside the exact band,
    /// trilinear error within its sqrt(3) h bound, far values are same-sign lower bounds.
    #[test]
    fn mesh_sdf_matches_brute_force_sign_and_grid_bounds() {
        for &(name, h, band) in &[
            ("bolt_m16x50.obj", 2.5e-4, 2e-3),
            ("nut_m16.obj", 2.5e-4, 2e-3),
            ("fixture_body.stl", 1e-3, 3e-3),
        ] {
            let mesh = load_asset_mesh(name);
            mesh.check_closed_oriented().unwrap();
            let t0 = std::time::Instant::now();
            let sdf = MeshSdf::new(mesh.clone(), h, band).unwrap();
            let build_s = t0.elapsed().as_secs_f64();
            let mut rng = Lcg(11);
            let pts = random_query_points(&mesh, &mut rng, 400, 2e-3);
            let (mut fd_ok, mut fd_n) = (0usize, 0usize);
            let mut max_grid_err: f64 = 0.0;
            for &p in &pts {
                let (d, n) = sdf.exact(p);
                let bf = brute_force_distance(&mesh, p);
                assert!((d.abs() - bf).abs() < 1e-12, "{name}: |exact| {d} vs brute force {bf} at {p:?}");
                if d.abs() > 1e-6 {
                    let inside = winding_number(&mesh, p) > 0.5;
                    assert_eq!(d < 0.0, inside, "{name}: sign mismatch d={d} at {p:?}");
                    fd_n += 1;
                    let eps = 1e-8;
                    let mut g = Vec3::ZERO;
                    for k in 0..3 {
                        let (mut pp, mut pm) = (p, p);
                        pp.0[k] += eps;
                        pm.0[k] -= eps;
                        g.0[k] = (sdf.exact(pp).0 - sdf.exact(pm).0) / (2.0 * eps);
                    }
                    if (g - n).norm() < 1e-4 {
                        fd_ok += 1;
                    }
                }
                let (dh, _) = sdf.signed_distance_and_normal(p);
                let (dg, _, in_band) = sdf.grid_value(p);
                if d.abs() < band {
                    assert_eq!(dh, d, "{name}: hybrid must be exact inside the band");
                }
                // The World's conservative advancement (continuous collision) needs a same-sign lower bound.
                assert!(dh * d > 0.0 && dh.abs() <= d.abs() + 1e-12, "{name}: hybrid {dh} overestimates exact {d} at {p:?}");
                if in_band {
                    max_grid_err = max_grid_err.max((dg - d).abs());
                    assert!((dg - d).abs() <= 3f64.sqrt() * h + 1e-9, "{name}: grid err {} > bound", (dg - d).abs());
                } else {
                    assert!(dg * d > 0.0 && dg.abs() <= d.abs() + 1e-9, "{name}: far value {dg} not a lower bound of {d}");
                }
            }
            assert!(fd_ok as f64 >= 0.97 * fd_n as f64, "{name}: gradient matches finite differences at {fd_ok}/{fd_n}");
            let t1 = std::time::Instant::now();
            let mut acc = 0.0;
            for _ in 0..20 {
                for &p in &pts {
                    acc += sdf.exact(p).0;
                }
            }
            let exact_us = t1.elapsed().as_secs_f64() * 1e6 / (20 * pts.len()) as f64;
            let t2 = std::time::Instant::now();
            for _ in 0..20 {
                for &p in &pts {
                    acc += sdf.signed_distance_and_normal(p).0;
                }
            }
            let hybrid_us = t2.elapsed().as_secs_f64() * 1e6 / (20 * pts.len()) as f64;
            let t3 = std::time::Instant::now();
            for _ in 0..20 {
                for &p in &pts {
                    acc += sdf.grid_value(p).0;
                }
            }
            let grid_us = t3.elapsed().as_secs_f64() * 1e6 / (20 * pts.len()) as f64;
            println!(
                "SDF {name}: {} tris, build {build_s:.3} s (h {:.2} mm, band {:.1} mm), exact {exact_us:.2} us/query, hybrid {hybrid_us:.2} us/query, grid only {grid_us:.3} us/query, grid max err {:.4} mm, fd grad ok {fd_ok}/{fd_n} [{acc:.1}]",
                mesh.tris.len(), h * 1e3, band * 1e3, max_grid_err * 1e3
            );
        }
    }

    /// Volume, centre of mass and inertia from the mesh vs the converter's manifest (dataset sidecars, full
    /// CAD). Washer (no threads, not decimated) checks the formula to 1%; the decimated bolt is within 5%.
    /// The nut mesh is printed only: its decimated visual mesh misses 11.6% of the sidecar volume.
    #[test]
    fn mass_properties_match_manifest() {
        // (file, volume m^3, com x, Ixx, Iyy, Izz per unit density, relative tolerance or none)
        for &(name, vol, com_x, ixx, iyy, izz, tol) in &[
            ("washer_m16.obj", 1.4390382494368315e-06, 0.0, 1.0797349708693165e-10, 1.0797349830682471e-10, 2.1378843801960116e-10, Some(0.01)),
            ("bolt_m16x50.obj", 1.3506720370144269e-05, 0.006103485, 6.285229401045136e-10, 4.933629546120034e-09, 4.9335453209871665e-09, Some(0.05)),
            ("nut_m16.obj", 4.786632351201268e-06, -3.188e-06, 3.4326528268942816e-10, 3.4321158036384853e-10, 5.147495952256598e-10, None),
        ] {
            let mp = load_asset_mesh(name).mass_properties(1.0);
            println!(
                "MASS {name}: vol {:.4e} (manifest {vol:.4e}, {:+.1}%), com_x {:.3} mm (manifest {:.3}), I diag {:.3e} {:.3e} {:.3e} (manifest {ixx:.3e} {iyy:.3e} {izz:.3e})",
                mp.volume, 100.0 * (mp.volume / vol - 1.0), mp.com.0[0] * 1e3, com_x * 1e3, mp.inertia_com.0[0][0], mp.inertia_com.0[1][1], mp.inertia_com.0[2][2]
            );
            if let Some(tol) = tol {
                assert!((mp.volume - vol).abs() < tol * vol, "{name}: volume {} vs {vol}", mp.volume);
                assert!((mp.com.0[0] - com_x).abs() < 1e-4, "{name}: com_x {} vs {com_x}", mp.com.0[0]);
                for (k, i_ref) in [ixx, iyy, izz].iter().enumerate() {
                    assert!((mp.inertia_com.0[k][k] - i_ref).abs() < 1.2 * tol * i_ref, "{name}: I[{k}] {} vs {i_ref}", mp.inertia_com.0[k][k]);
                }
            }
        }
    }

    /// The fixture mesh field vs the analytic ChamferedHole / HexPocket built from fixture_v3.json (M16 bore
    /// and M24 hex pocket). Inside the straight bore and pocket, where the analytic field is an exact
    /// distance, they must agree to 0.01 mm (the 96-gon bore has 0.005 mm sag). In the chamfer and lead-in
    /// zones the gap is printed: the analytic fields take plane distances there and miss the rim edges.
    #[test]
    fn fixture_mesh_matches_analytic_hole_and_pocket() {
        use crate::ipc::ContactGeometry;
        let sdf = MeshSdf::new(load_asset_mesh("fixture_body.stl"), 1e-3, 3e-3).unwrap();
        let mm = 1e-3;
        let cases = [
            (
                "bore_m16",
                ContactGeometry::ChamferedHole { center_xy: [7.2 * mm, 3.5 * mm], top_z: 115.0 * mm, depth: 55.0 * mm, hole_radius: 10.0 * mm, chamfer_depth: 8.0 * mm, chamfer_radius: 18.0 * mm },
                [7.2 * mm, 3.5 * mm],
                9.9 * mm,
                (60.1 * mm, 106.9 * mm),
                (107.0 * mm, 115.0 * mm),
            ),
            (
                "hex_m24",
                ContactGeometry::HexPocket { center_xy: [77.35 * mm, -82.5 * mm], top_z: 115.0 * mm, depth: 10.0 * mm, inradius: 20.5 * mm, yaw: std::f64::consts::FRAC_PI_6 },
                [77.35 * mm, -82.5 * mm],
                20.4 * mm,
                (105.1 * mm, 110.9 * mm),
                (111.0 * mm, 115.0 * mm),
            ),
        ];
        let mut rng = Lcg(5);
        for (name, geom, c, r_in, straight, lead) in cases {
            let (mut max_straight, mut max_lead, mut mean_lead, mut n_lead) = (0f64, 0f64, 0f64, 0usize);
            for i in 0..4000 {
                let in_lead = i % 2 == 1;
                let (z0, z1) = if in_lead { lead } else { straight };
                let ang = std::f64::consts::TAU * rng.next();
                let r = r_in * rng.next().sqrt();
                let p = Vec3::new(c[0] + r * ang.cos(), c[1] + r * ang.sin(), z0 + (z1 - z0) * rng.next());
                let (dm, _) = sdf.exact(p);
                let (da, _) = geom.signed_distance_and_normal(p);
                if dm <= 0.0 {
                    continue;
                }
                let e = (dm - da).abs();
                if in_lead {
                    max_lead = max_lead.max(e);
                    mean_lead += e;
                    n_lead += 1;
                } else {
                    max_straight = max_straight.max(e);
                }
            }
            println!(
                "FIXTURE {name}: mesh vs analytic, straight section max {:.4} mm; lead-in zone max {:.3} mm, mean {:.3} mm",
                max_straight / mm, max_lead / mm, mean_lead / n_lead as f64 / mm
            );
            assert!(max_straight < 0.01 * mm, "{name}: mesh and analytic differ by {} mm in the straight section", max_straight / mm);
            assert!(max_lead < 0.01 * mm, "{name}: mesh and analytic differ by {} mm in the lead-in zone", max_lead / mm);
        }
    }

    /// Samples lie on the surface, cover it within spacing + edge_spacing / 2, are never closer than
    /// edge_spacing / 2, and are denser on feature edges than on faces.
    #[test]
    fn surface_samples_cover_surface_and_densify_features() {
        for &(name, spacing, edge_spacing) in &[("bolt_m16x50.obj", 2e-3, 0.5e-3), ("washer_m16.obj", 1.5e-3, 0.5e-3)] {
            let mesh = load_asset_mesh(name);
            let sdf = MeshSdf::new(mesh.clone(), 5e-4, 1e-3).unwrap();
            let samples = sample_surface(&mesh, spacing, edge_spacing, 30.0);
            for &p in &samples {
                assert!(sdf.exact(p).0.abs() < 1e-9, "{name}: sample off the surface");
            }
            let mut min_pair = f64::INFINITY;
            for i in 0..samples.len() {
                for j in i + 1..samples.len() {
                    min_pair = min_pair.min((samples[i] - samples[j]).norm());
                }
            }
            assert!(min_pair >= 0.5 * edge_spacing - 1e-12, "{name}: samples {min_pair} apart");
            let mut rng = Lcg(3);
            let probes = random_query_points(&mesh, &mut rng, 2000, 0.0);
            let mut worst = 0f64;
            for (i, &q) in probes.iter().enumerate() {
                if i % 2 == 1 {
                    let nearest = samples.iter().map(|&s| (s - q).norm()).fold(f64::INFINITY, f64::min);
                    worst = worst.max(nearest);
                }
            }
            println!("SAMPLES {name}: {} samples, min pair {:.3} mm, worst coverage {:.3} mm", samples.len(), min_pair * 1e3, worst * 1e3);
            assert!(worst <= spacing + 0.5 * edge_spacing, "{name}: coverage {worst}");
        }
    }

    /// Body-vs-body contact: distance equals the exact world distance for rigid poses, and both 12-vectors of
    /// gradients match finite differences, also with a sheared (non-rigid) affine matrix on B.
    #[test]
    fn body_contact_gradients_match_finite_differences() {
        let washer = load_asset_mesh("washer_m16.obj");
        let nut = load_asset_mesh("nut_m16.obj");
        let sdf_nut = MeshSdf::new(nut, 2.5e-4, 2e-3).unwrap();
        let samples = sample_surface(&washer, 1.5e-3, 0.5e-3, 30.0);
        let pose = |p: Vec3, r: Mat3| {
            let mut q = [0.0; 12];
            q[0..3].copy_from_slice(&p.0);
            for c in 0..3 {
                q[3 + 3 * c..6 + 3 * c].copy_from_slice(&r.col(c).0);
            }
            q
        };
        // Washer resting 0.5 mm above the nut's top face, slightly tilted; B rigid then sheared.
        let q_a = pose(Vec3::new(0.001, -0.0005, 0.0074 + 0.0015 + 0.0005), Mat3::rot_x(0.03).mul_mat(Mat3::rot_z(0.2)));
        for shear in [0.0, 0.02] {
            let mut rb = Mat3::rot_y(0.01).mul_mat(Mat3::rot_z(-0.4));
            rb.0[0][1] += shear;
            let q_b = pose(Vec3::new(0.0002, 0.0001, 0.0), rb);
            let contacts = body_mesh_contacts(&samples, &q_a, &sdf_nut, &q_b, 1.5e-3);
            assert!(contacts.len() > 20, "expected many washer samples near the nut face, got {}", contacts.len());
            let mut checked = 0;
            for c in contacts.iter().step_by(7) {
                let x = crate::abd::AffineBody::world_point(&q_a, samples[c.sample]);
                if shear == 0.0 {
                    let y = rb.transpose().mul_vec(x - Vec3::new(0.0002, 0.0001, 0.0));
                    assert!((sdf_nut.exact(y).0 - c.d).abs() < 1e-12);
                }
                let d_of = |qa: &[f64; 12], qb: &[f64; 12]| {
                    let k = body_mesh_contacts(&samples[c.sample..c.sample + 1], qa, &sdf_nut, qb, 1.0);
                    k[0].d
                };
                let eps = 1e-8;
                for i in 0..12 {
                    let (mut ap, mut am) = (q_a, q_a);
                    ap[i] += eps;
                    am[i] -= eps;
                    let fd_a = (d_of(&ap, &q_b) - d_of(&am, &q_b)) / (2.0 * eps);
                    let (mut bp, mut bm) = (q_b, q_b);
                    bp[i] += eps;
                    bm[i] -= eps;
                    let fd_b = (d_of(&q_a, &bp) - d_of(&q_a, &bm)) / (2.0 * eps);
                    assert!((fd_a - c.grad_a[i]).abs() < 1e-5, "grad_a[{i}] {} vs fd {fd_a}", c.grad_a[i]);
                    assert!((fd_b - c.grad_b[i]).abs() < 1e-5, "grad_b[{i}] {} vs fd {fd_b}", c.grad_b[i]);
                }
                checked += 1;
            }
            assert!(checked > 3);
        }
    }

    /// Do the vendored (decimated) thread meshes mate? Coaxial nut on the bolt, searched over 24 rotations x
    /// 40 axial offsets across one pitch: the best placement's minimum signed distance between the nut's
    /// thread vertices and the bolt field (and the bolt's vertices and the nut field). Negative at the best
    /// placement means the meshes interpenetrate wherever the nut is: unusable for threaded contact.
    #[test]
    fn decimated_thread_meshes_interpenetrate_at_every_placement() {
        let bolt = load_asset_mesh("bolt_m16x50.obj");
        let nut = load_asset_mesh("nut_m16.obj");
        let sdf_bolt = MeshSdf::new(bolt.clone(), 2.5e-4, 1e-3).unwrap();
        let sdf_nut = MeshSdf::new(nut.clone(), 2.5e-4, 1e-3).unwrap();
        let nut_thread: Vec<Vec3> = nut.verts.iter().copied().filter(|v| (v.0[0].powi(2) + v.0[1].powi(2)).sqrt() < 8.7e-3).collect();
        let pitch = 2e-3;
        let mut best = (f64::NEG_INFINITY, 0.0, 0.0);
        for ia in 0..24 {
            let theta = std::f64::consts::TAU * ia as f64 / 24.0;
            let rot = Mat3::rot_x(theta).mul_mat(Mat3::rot_y(std::f64::consts::FRAC_PI_2));
            for io in 0..40 {
                let x0 = -5e-3 + pitch * io as f64 / 40.0;
                let pos = Vec3::new(x0, 0.0, 0.0);
                let mut worst = f64::INFINITY;
                for &v in &nut_thread {
                    worst = worst.min(sdf_bolt.signed_distance_and_normal(rot.mul_vec(v) + pos).0);
                }
                for &v in &bolt.verts {
                    if (v.0[0] - x0).abs() < 7.4e-3 && (v.0[1].powi(2) + v.0[2].powi(2)).sqrt() > 6e-3 {
                        worst = worst.min(sdf_nut.signed_distance_and_normal(rot.transpose().mul_vec(v - pos)).0);
                    }
                }
                if worst > best.0 {
                    best = (worst, theta, x0);
                }
            }
        }
        println!("THREADS mesh nut on mesh bolt: best placement min signed distance {:.3} mm (theta {:.1} deg, x {:.3} mm)", best.0 * 1e3, best.1.to_degrees(), best.2 * 1e3);
        assert!(best.0 < 0.0, "decimated meshes unexpectedly mate with clearance {}", best.0);
    }
}

