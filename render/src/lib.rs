//! Batched multi-environment, multi-camera RGB + linear depth renderer (wgpu; Metal on macOS).
//!
//! The scene is a baked triangle soup (benchmarks/export_render_scene.py: geometry and poses from the
//! organisers' rc_engine MuJoCo model). Each environment has its own body poses; every (environment,
//! camera) pair is one tile of an atlas texture. `Mode::Instanced` draws the whole batch with one
//! instanced draw call per atlas; `Mode::ViewportPerTile` issues one draw per tile with a viewport
//! (same pass); `Mode::SubmitPerTile` renders, copies and waits per tile, the way a one-camera-at-a-time
//! renderer works. All three produce the same images up to rasterisation rounding.

use std::path::Path;

use bytemuck::{Pod, Zeroable};
use serde::Deserialize;
use wgpu::util::DeviceExt;

#[derive(Deserialize, Clone, Debug)]
pub struct GeomDesc {
    pub name: String,
    pub body: usize,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub tri_offset: usize,
    pub n_tri: usize,
    /// MuJoCo material specular and shininess (Blinn exponent 128 * shininess).
    pub specular: f64,
    pub shininess: f64,
}

#[derive(Deserialize, Clone, Debug)]
pub struct LightDesc {
    /// Direction the light travels (world); every exported light is directional and world-fixed.
    pub dir: [f64; 3],
    /// Light position: MuJoCo starts a directional light's shadow box here (the near plane), so geometry
    /// behind the light (the room ceiling) casts no shadow.
    pub pos: [f64; 3],
    pub ambient: [f64; 3],
    pub diffuse: [f64; 3],
    pub specular: [f64; 3],
    pub castshadow: bool,
}

/// c = gain * (Y + saturation (lin - Y)) + black on linear light (Y: Rec.709 luma), clamped, then sRGB encoded.
#[derive(Deserialize, Clone, Debug)]
pub struct ResponseDesc {
    pub gain: [f64; 3],
    pub saturation: f64,
    pub black: [f64; 3],
}

#[derive(Deserialize, Clone, Debug)]
pub struct HeadlightDesc {
    pub ambient: [f64; 3],
    pub diffuse: [f64; 3],
    pub specular: [f64; 3],
    pub active: bool,
}

/// MuJoCo's lights for the room as rc_engine sets them, and its shadow box (half size shadowclip * extent
/// around the model centre).
#[derive(Deserialize, Clone, Debug)]
pub struct LightingDesc {
    pub lights: Vec<LightDesc>,
    pub headlight: HeadlightDesc,
    pub center: [f64; 3],
    pub extent: f64,
    pub shadowclip: f64,
    pub shadowsize: u32,
}

#[derive(Deserialize, Clone, Debug)]
pub struct CamDesc {
    pub body: usize,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub fovy: f64,
}

/// What ultisim needs to pose the arm itself (benchmarks/export_render_scene.py `arm`).
#[derive(Deserialize, Clone, Debug)]
pub struct ArmDesc {
    pub base_body: usize,
    /// UR base_link world pose (x, y, z, qw, qx, qy, qz).
    pub base_world: [f64; 7],
    /// Scene body ids of `ultisim::arm::ARM_BODIES`, same order.
    pub bodies: Vec<usize>,
    /// qpos addresses of the six arm joints.
    pub qpos_adr: Vec<usize>,
    pub gripper_base: usize,
}

#[derive(Deserialize, Clone, Debug)]
pub struct SceneDesc {
    pub n_bodies: usize,
    pub lighting: LightingDesc,
    /// Fitted camera response per camera name (benchmarks/real_fidelity.py). Absent: the renderer writes its
    /// linear light values directly, as MuJoCo does.
    #[serde(default)]
    pub camera_response: Option<std::collections::BTreeMap<String, ResponseDesc>>,
    pub body_names: Vec<String>,
    pub body_parent: Vec<usize>,
    pub arm: ArmDesc,
    /// MuJoCo qpos of every frame (the arm joint angles are read from here).
    pub qpos: Vec<Vec<f64>>,
    pub geoms: Vec<GeomDesc>,
    pub cameras: std::collections::BTreeMap<String, CamDesc>,
    pub znear: f64,
    pub zfar: f64,
    /// Per frame: n_bodies x (x, y, z, qw, qx, qy, qz) world poses.
    pub frames: Vec<Vec<f64>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    pub col: [f32; 3],
    pub geom: u32,
}

pub struct Scene {
    pub desc: SceneDesc,
    pub vertices: Vec<Vertex>,
    /// Camera names in render order.
    pub cam_names: Vec<String>,
    /// Gripper linkage bodies (descendants of the gripper base); they keep their baked pose relative
    /// to the gripper base when ultisim poses the arm.
    pub linkage: Vec<usize>,
}

/// Camera order of the policy (rc_engine cameras.py three_view).
pub const CAMERAS: [&str; 3] = ["wrist", "left", "right"];

impl Scene {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let json = std::fs::read_to_string(dir.join("scene.json")).map_err(|e| format!("scene.json: {e}"))?;
        let desc: SceneDesc = serde_json::from_str(&json).map_err(|e| format!("scene.json: {e}"))?;
        let raw = std::fs::read(dir.join("tris.bin")).map_err(|e| format!("tris.bin: {e}"))?;
        let floats: &[f32] = bytemuck::try_cast_slice(&raw).map_err(|e| format!("tris.bin: {e:?}"))?;
        let mut vertices = Vec::with_capacity(floats.len() / 9);
        for (gi, g) in desc.geoms.iter().enumerate() {
            for v in g.tri_offset * 3..(g.tri_offset + g.n_tri) * 3 {
                let f = &floats[v * 9..v * 9 + 9];
                vertices.push(Vertex {
                    pos: [f[0], f[1], f[2]],
                    nrm: [f[3], f[4], f[5]],
                    col: [f[6], f[7], f[8]],
                    geom: gi as u32,
                });
            }
        }
        if vertices.len() * 9 != floats.len() {
            return Err(format!("tris.bin has {} vertices, geoms cover {}", floats.len() / 9, vertices.len()));
        }
        for f in &desc.frames {
            if f.len() != desc.n_bodies * 7 {
                return Err(format!("frame has {} values, expected {}", f.len(), desc.n_bodies * 7));
            }
        }
        let cam_names = CAMERAS.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for c in &cam_names {
            if !desc.cameras.contains_key(c) {
                return Err(format!("scene has no camera {c}"));
            }
        }
        if desc.arm.bodies.len() != ultisim::arm::ARM_BODIES.len() || desc.arm.qpos_adr.len() != 6 {
            return Err("scene arm description does not match ultisim::arm::ARM_BODIES".into());
        }
        let linkage = linkage_bodies(&desc.body_parent, desc.arm.gripper_base);
        Ok(Self { desc, vertices, cam_names, linkage })
    }

    pub fn arm_q(&self, f: usize) -> [f64; 6] {
        let qpos = &self.desc.qpos[f];
        std::array::from_fn(|j| qpos[self.desc.arm.qpos_adr[j]])
    }

    /// `baked` (n_bodies x 7 world poses) with the arm posed by ultisim's own kinematics
    /// (`ultisim::arm::arm_body_poses`) at joint angles `q`; gripper linkage bodies follow the new
    /// gripper base with their baked relative pose; every other body is unchanged.
    pub fn pose_arm(&self, baked: &[f64], q: &[f64; 6]) -> Vec<f64> {
        let a = &self.desc.arm;
        let base = pose([a.base_world[0], a.base_world[1], a.base_world[2]], [a.base_world[3], a.base_world[4], a.base_world[5], a.base_world[6]]);
        let mut out = baked.to_vec();
        for (&b, p) in a.bodies.iter().zip(ultisim::arm::arm_body_poses(q)) {
            write_pose(&mut out, b, &mul(&base, &arm_m4(&p)));
        }
        let to_new = mul(&body_pose(&out, a.gripper_base), &rigid_inv(&body_pose(baked, a.gripper_base)));
        for &b in &self.linkage {
            write_pose(&mut out, b, &mul(&to_new, &body_pose(baked, b)));
        }
        out
    }

    /// Frame `f` posed by ultisim (`pose_arm` with the frame's joint angles).
    pub fn ultisim_frame(&self, f: usize) -> Vec<f64> {
        self.pose_arm(&self.desc.frames[f], &self.arm_q(f))
    }
}

/// Bodies whose parent chain reaches `root` (root excluded).
fn linkage_bodies(parent: &[usize], root: usize) -> Vec<usize> {
    (0..parent.len())
        .filter(|&b| {
            let mut c = b;
            while c != 0 && c != root {
                c = parent[c];
            }
            c == root && b != root
        })
        .collect()
}

fn arm_m4(p: &ultisim::arm::Pose) -> M4 {
    let mut m = [[0.0; 4]; 4];
    for i in 0..3 {
        m[i][..3].copy_from_slice(&p.rot.0[i]);
        m[i][3] = p.pos.0[i];
    }
    m[3][3] = 1.0;
    m
}

/// Unit quaternion (w, x, y, z) of a rotation matrix (Shepperd's method).
pub fn mat_quat(m: &M4) -> [f64; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    };
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q.map(|v| v / n)
}

pub fn write_pose(frame: &mut [f64], b: usize, m: &M4) {
    let q = mat_quat(m);
    frame[b * 7..b * 7 + 7].copy_from_slice(&[m[0][3], m[1][3], m[2][3], q[0], q[1], q[2], q[3]]);
}

/// Deduplicate bit-identical vertices of a triangle soup: (unique vertices, index list).
pub fn index_soup(soup: &[Vertex]) -> (Vec<Vertex>, Vec<u32>) {
    let mut map = std::collections::HashMap::with_capacity(soup.len());
    let mut verts = Vec::new();
    let idx = soup
        .iter()
        .map(|v| {
            let key: [u32; 10] = bytemuck::cast(*v);
            *map.entry(key).or_insert_with(|| {
                verts.push(*v);
                (verts.len() - 1) as u32
            })
        })
        .collect();
    (verts, idx)
}

/// Vertex-clustering decimation: per geom, snap vertices to a `cell`-metre grid in the geom frame,
/// replace each cluster by its mean (normal renormalised, colour averaged), drop collapsed triangles.
pub fn decimate(soup: &[Vertex], cell: f32) -> Vec<Vertex> {
    use std::collections::HashMap;
    let key = |v: &Vertex| -> (u32, [i32; 3]) {
        (v.geom, [(v.pos[0] / cell).floor() as i32, (v.pos[1] / cell).floor() as i32, (v.pos[2] / cell).floor() as i32])
    };
    let mut acc: HashMap<(u32, [i32; 3]), ([f32; 9], f32)> = HashMap::new();
    for v in soup {
        let e = acc.entry(key(v)).or_insert(([0.0; 9], 0.0));
        for i in 0..3 {
            e.0[i] += v.pos[i];
            e.0[3 + i] += v.nrm[i];
            e.0[6 + i] += v.col[i];
        }
        e.1 += 1.0;
    }
    let rep = |v: &Vertex| -> Vertex {
        let (s, n) = acc[&key(v)];
        let nl = (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]).sqrt().max(1e-12);
        Vertex {
            pos: [s[0] / n, s[1] / n, s[2] / n],
            nrm: [s[3] / nl, s[4] / nl, s[5] / nl],
            col: [s[6] / n, s[7] / n, s[8] / n],
            geom: v.geom,
        }
    };
    let mut out = Vec::new();
    for t in soup.chunks_exact(3) {
        let (a, b, c) = (key(&t[0]), key(&t[1]), key(&t[2]));
        if a != b && b != c && a != c {
            out.extend([rep(&t[0]), rep(&t[1]), rep(&t[2])]);
        }
    }
    out
}

// ---------- small f64 rigid-transform math (row-major 4x4) ----------

pub type M4 = [[f64; 4]; 4];

pub fn quat_mat(q: [f64; 4]) -> [[f64; 3]; 3] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

pub fn pose(p: [f64; 3], q: [f64; 4]) -> M4 {
    let r = quat_mat(q);
    let mut m = [[0.0; 4]; 4];
    for i in 0..3 {
        m[i][..3].copy_from_slice(&r[i]);
        m[i][3] = p[i];
    }
    m[3][3] = 1.0;
    m
}

pub fn mul(a: &M4, b: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

/// Inverse of a rigid transform.
pub fn rigid_inv(m: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = m[j][i];
        }
        r[i][3] = -(0..3).map(|k| m[k][i] * m[k][3]).sum::<f64>();
    }
    r[3][3] = 1.0;
    r
}

/// Right-handed perspective looking down -z (MuJoCo / OpenGL camera frame), wgpu depth range [0, 1].
pub fn perspective(fovy_deg: f64, aspect: f64, near: f64, far: f64) -> M4 {
    let f = 1.0 / (fovy_deg.to_radians() * 0.5).tan();
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), near * far / (near - far)],
        [0.0, 0.0, -1.0, 0.0],
    ]
}

/// Column-major f32 for WGSL mat4x4.
fn gpu_mat(m: &M4) -> [[f32; 4]; 4] {
    let mut o = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            o[c][r] = m[r][c] as f32;
        }
    }
    o
}

pub fn body_pose(frame: &[f64], b: usize) -> M4 {
    let v = &frame[b * 7..b * 7 + 7];
    pose([v[0], v[1], v[2]], [v[3], v[4], v[5], v[6]])
}

/// World pose of a camera in a frame (camera looks along its -z, y up).
pub fn camera_world(frame: &[f64], cam: &CamDesc) -> M4 {
    mul(&body_pose(frame, cam.body), &pose(cam.pos, cam.quat))
}

// ---------- GPU renderer ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Instanced,
    ViewportPerTile,
    SubmitPerTile,
}

#[derive(Clone, Copy, Debug)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub mode: Mode,
    /// Also render and read back linear depth (metres along the camera axis).
    pub depth: bool,
    /// Read images back to host memory (tile-major RGB u8 and depth f32); off measures GPU-only cost.
    pub readback: bool,
    /// Largest atlas side in pixels; bigger batches are split into several atlases.
    pub max_atlas: u32,
    /// Draw deduplicated indexed vertices (post-transform vertex reuse) instead of a triangle soup.
    pub indexed: bool,
    pub lighting: Lighting,
    /// Shadow map side in pixels, one map per (environment, shadow-casting light); 0 turns shadows off.
    pub shadow_size: u32,
    /// Render every light term (All) or one only, for fitting light intensities (images are linear in them).
    pub solo: Solo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solo {
    All,
    /// The ambient terms only.
    Ambient,
    /// The direct term of light i (0 = headlight when active, then the scene lights in order).
    Light(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lighting {
    /// Headlight-like Lambert plus a fixed light from above (no scene lights).
    Legacy,
    /// MuJoCo's headlight and scene lights with Blinn specular.
    MuJoCo,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightGpu {
    vp: [[f32; 4]; 4],
    dir: [f32; 4],
    ambient: [f32; 4],
    diffuse: [f32; 4],
    specular: [f32; 4],
    info: [f32; 4],
}

/// Orthographic view-projection of a directional light's shadow box: from the light position `eye` along
/// `dir`, half width `half`, depth 0 .. 4 half; wgpu depth range [0, 1].
pub fn directional_shadow_vp(dir: [f64; 3], eye: [f64; 3], half: f64) -> M4 {
    let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let z = [-dir[0] / n, -dir[1] / n, -dir[2] / n];
    let up = if z[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let x = cross(up, z);
    let xn = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    let x = [x[0] / xn, x[1] / xn, x[2] / xn];
    let y = cross(z, x);
    let mut cam = [[0.0; 4]; 4];
    for i in 0..3 {
        cam[i] = [x[i], y[i], z[i], eye[i]];
    }
    cam[3][3] = 1.0;
    let far = 4.0 * half;
    let proj = [
        [1.0 / half, 0.0, 0.0, 0.0],
        [0.0, 1.0 / half, 0.0, 0.0],
        [0.0, 0.0, -1.0 / far, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    mul(&proj, &rigid_inv(&cam))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileGpu {
    vp: [[f32; 4]; 4],
    view_z: [f32; 4],
    rect: [f32; 4],
    eye: [f32; 4],
    pix: [f32; 4],
}

/// Host images for one batch: tile t = env * n_cams + cam.
pub struct Images {
    pub n_tiles: usize,
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub depth: Vec<f32>,
}

impl Images {
    pub fn rgb_tile(&self, t: usize) -> &[u8] {
        let n = self.width * self.height * 3;
        &self.rgb[t * n..(t + 1) * n]
    }
    pub fn depth_tile(&self, t: usize) -> &[f32] {
        let n = self.width * self.height;
        &self.depth[t * n..(t + 1) * n]
    }
}

pub struct Renderer {
    pub cfg: RenderConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    vbuf: wgpu::Buffer,
    ibuf: Option<wgpu::Buffer>,
    /// Vertices (soup) or indices (indexed) per draw.
    n_vertices: u32,
    n_geoms: usize,
    params: wgpu::Buffer,
    pub adapter_name: String,
    light_layout: wgpu::BindGroupLayout,
    mats: wgpu::Buffer,
    lights: wgpu::Buffer,
    shadow_cmp: wgpu::Sampler,
    /// 1x1 single-layer map bound when shadows are off.
    no_shadow: wgpu::TextureView,
    shadow_pipeline: wgpu::RenderPipeline,
    shadow_layout: wgpu::BindGroupLayout,
    shadow_vp: wgpu::Buffer,
    shadow_params: wgpu::Buffer,
    /// Shadow-casting lights.
    n_shadow: u32,
    response: wgpu::Buffer,
}

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const ZBUF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct Atlas {
    tiles_x: u32,
    tiles_y: u32,
    color: wgpu::Texture,
    depth_out: wgpu::Texture,
    zbuf: wgpu::Texture,
    color_buf: wgpu::Buffer,
    depth_buf: wgpu::Buffer,
    row_bytes: u32,
}

impl Renderer {
    pub fn new(scene: &Scene, cfg: RenderConfig) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or("no GPU adapter")?;
        let adapter_name = format!("{} ({:?})", adapter.get_info().name, adapter.get_info().backend);
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device: {e}"))?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("batch"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let storage = |b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                storage(0),
                storage(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lights"),
            entries: &[
                storage(0),
                storage(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                storage(4),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout, &light_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("batch"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Uint32],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: DEPTH_OUT_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: ZBUF_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let (verts, indices) = if cfg.indexed {
            let (v, i) = index_soup(&scene.vertices);
            (v, Some(i))
        } else {
            (scene.vertices.clone(), None)
        };
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = indices.as_ref().map(|i| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("indices"),
                contents: bytemuck::cast_slice(i),
                usage: wgpu::BufferUsages::INDEX,
            })
        });
        // Lights: the headlight first (direction set per camera in the shader), then the scene lights.
        let lt = &scene.desc.lighting;
        let half = lt.shadowclip * lt.extent;
        let f3 = |v: [f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32, 0.0];
        let mut lights = Vec::new();
        let hl = &lt.headlight;
        if hl.active {
            lights.push(LightGpu { vp: [[0.0; 4]; 4], dir: [0.0; 4], ambient: f3(hl.ambient), diffuse: f3(hl.diffuse), specular: f3(hl.specular), info: [-1.0, 0.0, 1.0, 0.0] });
        }
        let mut shadow_vps = Vec::new();
        for l in &lt.lights {
            let vp = directional_shadow_vp(l.dir, l.pos, half);
            let slot = if l.castshadow {
                shadow_vps.push(gpu_mat(&vp));
                shadow_vps.len() as f32 - 1.0
            } else {
                -1.0
            };
            lights.push(LightGpu { vp: gpu_mat(&vp), dir: f3(l.dir), ambient: f3(l.ambient), diffuse: f3(l.diffuse), specular: f3(l.specular), info: [slot, 0.0, 0.0, 0.0] });
        }
        let n_shadow = shadow_vps.len() as u32;
        for l in &mut lights {
            l.info[1] = n_shadow as f32;
        }
        let n_lights = lights.len() as u32;
        if lights.is_empty() {
            lights.push(LightGpu::zeroed());
        }
        if shadow_vps.is_empty() {
            shadow_vps.push([[0.0; 4]; 4]);
        }
        let solo_bits = match cfg.solo {
            Solo::All => 0,
            Solo::Ambient => 4 | (255 << 8),
            Solo::Light(i) => {
                assert!(i < 255, "solo light index {i}");
                4 | (i << 8)
            }
        };
        let responses: Vec<[f32; 8]> = match &scene.desc.camera_response {
            Some(map) => scene
                .cam_names
                .iter()
                .map(|c| {
                    let r = map.get(c).unwrap_or_else(|| panic!("camera_response has no camera {c}"));
                    let g = r.gain.map(|v| v as f32);
                    let b = r.black.map(|v| v as f32);
                    [g[0], g[1], g[2], r.saturation as f32, b[0], b[1], b[2], 0.0]
                })
                .collect(),
            None => vec![[0.0; 8]],
        };
        let response_bit = if scene.desc.camera_response.is_some() && cfg.solo == Solo::All { 8 } else { 0 };
        let flags = u32::from(cfg.lighting == Lighting::MuJoCo) | (u32::from(cfg.shadow_size > 0 && n_shadow > 0) << 1) | solo_bits | response_bit;
        let response_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("response"),
            contents: bytemuck::cast_slice(&responses),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::cast_slice(&[scene.desc.geoms.len() as u32, scene.cam_names.len() as u32, n_lights, flags]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mats_data: Vec<[f32; 4]> = scene.desc.geoms.iter().map(|g| [g.specular as f32, g.shininess as f32, 0.0, 0.0]).collect();
        let mats = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mats"),
            contents: bytemuck::cast_slice(&mats_data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lights"),
            contents: bytemuck::cast_slice(&lights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let shadow_cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow compare"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let no_shadow = Self::shadow_texture(&device, 1, 1)
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let shadow_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shadow.wgsl").into()),
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow"),
            entries: &[
                storage(0),
                storage(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&shadow_layout],
            push_constant_ranges: &[],
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    // Same buffer as the main pass: position at byte 0, geom index at byte 36.
                    attributes: &[
                        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 36, shader_location: 3 },
                    ],
                }],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: ZBUF_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let shadow_vp = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow vp"),
            contents: bytemuck::cast_slice(&shadow_vps),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let shadow_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow params"),
            contents: bytemuck::cast_slice(&[scene.desc.geoms.len() as u32, n_shadow.max(1), 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        Ok(Self {
            cfg,
            device,
            queue,
            pipeline,
            layout,
            vbuf,
            ibuf,
            n_vertices: scene.vertices.len() as u32,
            n_geoms: scene.desc.geoms.len(),
            params,
            adapter_name,
            light_layout,
            mats,
            lights: lights_buf,
            shadow_cmp,
            no_shadow,
            shadow_pipeline,
            shadow_layout,
            shadow_vp,
            shadow_params,
            n_shadow,
            response: response_buf,
        })
    }

    fn shadow_texture(device: &wgpu::Device, size: u32, layers: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow maps"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: ZBUF_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    /// Render the shadow maps of every (environment, shadow-casting light) into one texture array.
    fn render_shadows(&self, mbuf: &wgpu::Buffer, n_envs: usize) -> wgpu::TextureView {
        let layers = n_envs as u32 * self.n_shadow;
        let tex = Self::shadow_texture(&self.device, self.cfg.shadow_size, layers);
        let sbind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.shadow_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: mbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.shadow_vp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.shadow_params.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        for layer in 0..layers {
            let view = tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &sbind, &[]);
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            match &self.ibuf {
                Some(ib) => {
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..self.n_vertices, 0, layer..layer + 1);
                }
                None => pass.draw(0..self.n_vertices, layer..layer + 1),
            }
        }
        self.queue.submit([enc.finish()]);
        tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
    }

    fn atlas(&self, n_tiles: u32) -> Atlas {
        let (w, h) = (self.cfg.width, self.cfg.height);
        let max_x = (self.cfg.max_atlas / w).max(1);
        let max_y = (self.cfg.max_atlas / h).max(1);
        let tiles_x = n_tiles.min(max_x);
        let tiles_y = n_tiles.div_ceil(tiles_x).min(max_y);
        let size = wgpu::Extent3d { width: tiles_x * w, height: tiles_y * h, depth_or_array_layers: 1 };
        let tex = |format, usage| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let out_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let row_bytes = (size.width * 4).div_ceil(256) * 256;
        let buf = |label| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (row_bytes * size.height) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        Atlas {
            tiles_x,
            tiles_y,
            color: tex(COLOR_FORMAT, out_usage),
            depth_out: tex(DEPTH_OUT_FORMAT, out_usage),
            zbuf: tex(ZBUF_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT),
            color_buf: buf("color readback"),
            depth_buf: buf("depth readback"),
            row_bytes,
        }
    }

    /// Render every camera of every environment; environment e uses body poses `frames[e]`
    /// (n_bodies x (x, y, z, qw, qx, qy, qz)).
    pub fn render(&self, scene: &Scene, frames: &[&[f64]]) -> Images {
        let (w, h) = (self.cfg.width, self.cfg.height);
        let n_cams = scene.cam_names.len();
        let n_tiles = frames.len() * n_cams;
        // Per (env, geom) model matrices and per tile camera data.
        let mut models = Vec::with_capacity(frames.len() * self.n_geoms);
        let mut cams = Vec::with_capacity(n_tiles);
        let geom_local: Vec<M4> = scene.desc.geoms.iter().map(|g| pose(g.pos, g.quat)).collect();
        for &frame in frames {
            assert_eq!(frame.len(), scene.desc.n_bodies * 7, "frame size");
            for (g, local) in scene.desc.geoms.iter().zip(&geom_local) {
                models.push(gpu_mat(&mul(&body_pose(frame, g.body), local)));
            }
            for name in &scene.cam_names {
                let cam = &scene.desc.cameras[name];
                let world = camera_world(frame, cam);
                let view = rigid_inv(&world);
                let p = perspective(cam.fovy, w as f64 / h as f64, scene.desc.znear, scene.desc.zfar);
                cams.push((mul(&p, &view), view[2], [world[0][3], world[1][3], world[2][3]]));
            }
        }
        let atlas = self.atlas(n_tiles as u32);
        let per_atlas = (atlas.tiles_x * atlas.tiles_y) as usize;
        let instanced = self.cfg.mode == Mode::Instanced;
        let per_tile_submit = self.cfg.mode == Mode::SubmitPerTile;
        // Atlas cell of tile t (SubmitPerTile renders every tile alone at the origin).
        let cell = |t: usize| -> (u32, u32) {
            if per_tile_submit {
                return (0, 0);
            }
            let local = (t % per_atlas) as u32;
            (local % atlas.tiles_x, local / atlas.tiles_x)
        };
        let tiles: Vec<TileGpu> = cams
            .iter()
            .enumerate()
            .map(|(t, (vp, vz, eye))| {
                let (tx, ty) = cell(t);
                let (aw, ah) = ((atlas.tiles_x * w) as f32, (atlas.tiles_y * h) as f32);
                let (x0, y0) = ((tx * w) as f32, (ty * h) as f32);
                let rect = if instanced {
                    let (sx, sy) = (w as f32 / aw, h as f32 / ah);
                    // tile centre in NDC (y up)
                    [sx, sy, (x0 + 0.5 * w as f32) / aw * 2.0 - 1.0, 1.0 - (y0 + 0.5 * h as f32) / ah * 2.0]
                } else {
                    [1.0, 1.0, 0.0, 0.0]
                };
                TileGpu {
                    vp: gpu_mat(vp),
                    view_z: [vz[0] as f32, vz[1] as f32, vz[2] as f32, vz[3] as f32],
                    rect,
                    eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32, 1.0],
                    pix: [x0, y0, x0 + w as f32, y0 + h as f32],
                }
            })
            .collect();
        let mbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("models"),
            contents: bytemuck::cast_slice(&models),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tiles"),
            contents: bytemuck::cast_slice(&tiles),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let shadow_view = if self.cfg.shadow_size > 0 && self.n_shadow > 0 && self.cfg.lighting == Lighting::MuJoCo {
            Some(self.render_shadows(&mbuf, frames.len()))
        } else {
            None
        };
        let light_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.light_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.mats.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(shadow_view.as_ref().unwrap_or(&self.no_shadow)) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.shadow_cmp) },
                wgpu::BindGroupEntry { binding: 4, resource: self.response.as_entire_binding() },
            ],
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: mbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
            ],
        });

        let mut out = Images {
            n_tiles,
            width: w as usize,
            height: h as usize,
            rgb: if self.cfg.readback { vec![0; n_tiles * (w * h * 3) as usize] } else { Vec::new() },
            depth: if self.cfg.readback && self.cfg.depth { vec![0.0; n_tiles * (w * h) as usize] } else { Vec::new() },
        };
        // Work units: (first tile, tile count, atlas-local tiles drawn by one pass).
        let units: Vec<(usize, usize)> = match self.cfg.mode {
            Mode::SubmitPerTile => (0..n_tiles).map(|t| (t, 1)).collect(),
            _ => (0..n_tiles).step_by(per_atlas).map(|t| (t, per_atlas.min(n_tiles - t))).collect(),
        };
        for (first, count) in units {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let cv = atlas.color.create_view(&Default::default());
                let dv = atlas.depth_out.create_view(&Default::default());
                let zv = atlas.zbuf.create_view(&Default::default());
                let mut color_targets = vec![Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                color_targets.push(Some(wgpu::RenderPassColorAttachment {
                    view: &dv,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }),
                        store: if self.cfg.depth { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard },
                    },
                }));
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &color_targets,
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &zv,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.set_bind_group(1, &light_bind, &[]);
                pass.set_vertex_buffer(0, self.vbuf.slice(..));
                if let Some(ib) = &self.ibuf {
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                }
                let nv = self.n_vertices;
                let indexed = self.ibuf.is_some();
                let draw = |pass: &mut wgpu::RenderPass, inst: std::ops::Range<u32>| {
                    if indexed {
                        pass.draw_indexed(0..nv, 0, inst);
                    } else {
                        pass.draw(0..nv, inst);
                    }
                };
                match self.cfg.mode {
                    Mode::Instanced => draw(&mut pass, first as u32..(first + count) as u32),
                    Mode::ViewportPerTile | Mode::SubmitPerTile => {
                        for t in first..first + count {
                            let p = &tiles[t].pix;
                            pass.set_viewport(p[0], p[1], w as f32, h as f32, 0.0, 1.0);
                            draw(&mut pass, t as u32..t as u32 + 1);
                        }
                    }
                }
            }
            if self.cfg.readback {
                let rows = if per_tile_submit { h } else { atlas.tiles_y * h };
                let copy = |enc: &mut wgpu::CommandEncoder, tex: &wgpu::Texture, buf: &wgpu::Buffer| {
                    enc.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        wgpu::TexelCopyBufferInfo {
                            buffer: buf,
                            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(atlas.row_bytes), rows_per_image: Some(rows) },
                        },
                        wgpu::Extent3d { width: atlas.tiles_x * w, height: rows, depth_or_array_layers: 1 },
                    );
                };
                copy(&mut enc, &atlas.color, &atlas.color_buf);
                if self.cfg.depth {
                    copy(&mut enc, &atlas.depth_out, &atlas.depth_buf);
                }
            }
            self.queue.submit([enc.finish()]);
            if !self.cfg.readback {
                continue;
            }
            let bufs: Vec<&wgpu::Buffer> =
                if self.cfg.depth { vec![&atlas.color_buf, &atlas.depth_buf] } else { vec![&atlas.color_buf] };
            for b in &bufs {
                b.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("readback map failed"));
            }
            self.device.poll(wgpu::Maintain::Wait);
            let cdata = atlas.color_buf.slice(..).get_mapped_range();
            let ddata = if self.cfg.depth { Some(atlas.depth_buf.slice(..).get_mapped_range()) } else { None };
            let (wu, hu) = (w as usize, h as usize);
            for t in first..first + count {
                let (tx, ty) = cell(t);
                for y in 0..hu {
                    let row = (ty as usize * hu + y) * atlas.row_bytes as usize + (tx as usize * wu) * 4;
                    let dst = (t * hu + y) * wu * 3;
                    for x in 0..wu {
                        out.rgb[dst + x * 3..dst + x * 3 + 3].copy_from_slice(&cdata[row + x * 4..row + x * 4 + 3]);
                    }
                    if let Some(d) = &ddata {
                        let src: &[f32] = bytemuck::cast_slice(&d[row..row + wu * 4]);
                        out.depth[(t * hu + y) * wu..(t * hu + y + 1) * wu].copy_from_slice(src);
                    }
                }
            }
            drop(cdata);
            drop(ddata);
            for b in bufs {
                b.unmap();
            }
        }
        if !self.cfg.readback {
            self.device.poll(wgpu::Maintain::Wait);
        }
        out
    }
}

/// photoreal's scene export directory (read only; owned by another session).
pub const PHOTOREAL_SCENE_DIR: &str = "/Users/aymeric/Documents/Code/DAVE/photoreal/web/assets/scene";

/// Readers and a writer for photoreal's formats (photoreal/export_scene.py, replay_real.py). Same world frame as
/// ours: MuJoCo world, z up, metres, table top at z = 0, quaternions (w, x, y, z), UR base at z = base_z.
pub mod photoreal {
    use serde::Deserialize;
    use std::collections::BTreeMap;
    use std::path::Path;

    #[derive(Deserialize, Debug)]
    pub struct Camera {
        pub body: usize,
        pub fovy: f64,
        pub pos: [f64; 3],
        pub quat: [f64; 4],
        pub size: [u32; 2],
    }

    #[derive(Deserialize, Debug)]
    pub struct Geom {
        pub name: String,
        pub body: usize,
    }

    #[derive(Deserialize, Debug)]
    pub struct Cell {
        pub base_z: f64,
    }

    #[derive(Deserialize, Debug)]
    pub struct SceneExport {
        /// MuJoCo body id (as a string) -> name.
        pub bodies: BTreeMap<String, String>,
        /// Body ids whose poses states files carry, in order.
        pub moving: Vec<usize>,
        pub geoms: Vec<Geom>,
        pub cameras: BTreeMap<String, Camera>,
        pub cell: Cell,
    }

    impl SceneExport {
        pub fn load(dir: &Path) -> Result<Self, String> {
            let text = std::fs::read_to_string(dir.join("scene.json")).map_err(|e| format!("photoreal scene.json: {e}"))?;
            serde_json::from_str(&text).map_err(|e| format!("photoreal scene.json: {e}"))
        }

        pub fn body_id(&self, name: &str) -> Option<usize> {
            self.bodies.iter().find(|(_, n)| n.as_str() == name).map(|(id, _)| id.parse().expect("body id"))
        }
    }

    #[derive(Deserialize, Debug)]
    pub struct Source {
        #[serde(default)]
        pub state: Vec<f64>,
    }

    /// states*.json: per frame, (x, y, z, qw, qx, qy, qz) of every body in `bodies`.
    #[derive(Deserialize, Debug)]
    pub struct States {
        pub bodies: Vec<usize>,
        pub frames: Vec<Vec<f64>>,
        #[serde(default)]
        pub source: Vec<Source>,
    }

    impl States {
        pub fn load(path: &Path) -> Result<Self, String> {
            let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
        }
    }

    /// Our frames (all scene bodies, our ids; `names[b]` = MuJoCo name of our body b) as a photoreal states
    /// file: photoreal's `moving` bodies, matched by name, so its viewer plays ultisim episodes.
    pub fn states_json(p: &SceneExport, names: &[String], frames: &[&[f64]], source: &[serde_json::Value]) -> String {
        let ours: Vec<usize> = p
            .moving
            .iter()
            .map(|id| {
                let name = &p.bodies[&id.to_string()];
                names.iter().position(|n| n == name).unwrap_or_else(|| panic!("ultisim scene has no body {name}"))
            })
            .collect();
        let out: Vec<Vec<f64>> = frames.iter().map(|f| ours.iter().flat_map(|&b| f[b * 7..b * 7 + 7].to_vec()).collect()).collect();
        serde_json::json!({"bodies": p.moving, "frames": out, "source": source}).to_string()
    }
}

pub fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().and_then(|mut wr| wr.write_image_data(rgb)).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Indexing is lossless; clustering with a cell far below the feature size changes nothing, and a
    /// coarse cell removes triangles.
    #[test]
    fn indexing_and_decimation() {
        let mut soup = Vec::new();
        for k in 0..20 {
            let z = k as f32 * 0.01;
            for p in [[0.0, 0.0, z], [0.01, 0.0, z], [0.0, 0.01, z], [0.01, 0.0, z], [0.01, 0.01, z], [0.0, 0.01, z]] {
                soup.push(Vertex { pos: p, nrm: [0.0, 0.0, 1.0], col: [0.5; 3], geom: (k % 2) as u32 });
            }
        }
        let (v, idx) = index_soup(&soup);
        assert!(v.len() < soup.len());
        let back: Vec<[f32; 3]> = idx.iter().map(|&i| v[i as usize].pos).collect();
        assert_eq!(back, soup.iter().map(|x| x.pos).collect::<Vec<_>>());
        assert_eq!(decimate(&soup, 1e-5).len(), soup.len());
        let coarse = decimate(&soup, 0.05);
        assert!(coarse.len() < soup.len() / 2, "{} of {}", coarse.len(), soup.len());
        assert!(coarse.iter().all(|x| x.geom < 2));
    }

    /// A point straight ahead of a posed camera lands at the image centre with its true distance.
    #[test]
    fn camera_projection_centre_and_depth() {
        for (q, d) in [([1.0, 0.0, 0.0, 0.0], 0.7), ([0.33919, 0.30810, 0.58864, 0.66596], 1.9)] {
            let cam = pose([0.3, -0.2, 0.5], q);
            let fwd = [-cam[0][2], -cam[1][2], -cam[2][2]];
            let p = [cam[0][3] + d * fwd[0], cam[1][3] + d * fwd[1], cam[2][3] + d * fwd[2], 1.0];
            let view = rigid_inv(&cam);
            let clip: Vec<f64> = mul(&perspective(54.9, 16.0 / 9.0, 0.02, 99.0), &view)
                .iter()
                .map(|r| (0..4).map(|k| r[k] * p[k]).sum())
                .collect();
            assert!((clip[0] / clip[3]).abs() < 1e-9 && (clip[1] / clip[3]).abs() < 1e-9);
            let vz: f64 = (0..4).map(|k| view[2][k] * p[k]).sum();
            assert!((-vz - d).abs() < 1e-9, "depth {} vs {d}", -vz);
        }
    }

    /// The instanced single-draw atlas gives the same images as one viewport draw per tile and one
    /// submit per tile, on a small synthetic scene with two environments.
    #[test]
    fn batching_modes_agree() {
        let mut vertices = Vec::new();
        // a unit-ish box as 12 triangles, geom 0
        let c = [[-1., -1., -1.], [1., -1., -1.], [1., 1., -1.], [-1., 1., -1.], [-1., -1., 1.], [1., -1., 1.], [1., 1., 1.], [-1., 1., 1.]];
        let faces = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]];
        for f in faces {
            for &i in &f {
                let p: [f32; 3] = [c[i][0] * 0.1, c[i][1] * 0.1, c[i][2] * 0.1];
                vertices.push(Vertex { pos: p, nrm: [c[i][0] as f32, c[i][1] as f32, c[i][2] as f32], col: [0.8, 0.5, 0.2], geom: 0 });
            }
        }
        let cam = |p: [f64; 3]| CamDesc { body: 0, pos: p, quat: [1.0, 0.0, 0.0, 0.0], fovy: 50.0 };
        let mut cameras = std::collections::BTreeMap::new();
        cameras.insert("wrist".into(), cam([0.0, 0.0, 0.6]));
        cameras.insert("left".into(), cam([0.05, 0.0, 0.8]));
        cameras.insert("right".into(), cam([-0.05, 0.03, 0.5]));
        let frame = |x: f64| vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.92, 0.2, 0.3, 0.1];
        let desc = SceneDesc {
            n_bodies: 2,
            lighting: LightingDesc {
                lights: vec![LightDesc { dir: [0.3, 0.2, -1.0], pos: [-0.6, -0.4, 2.0], ambient: [0.0; 3], diffuse: [0.6; 3], specular: [0.2; 3], castshadow: true }],
                headlight: HeadlightDesc { ambient: [0.4; 3], diffuse: [0.3; 3], specular: [0.5; 3], active: true },
                center: [0.0; 3],
                extent: 1.0,
                shadowclip: 1.0,
                shadowsize: 256,
            },
            camera_response: None,
            body_names: vec!["world".into(), "box".into()],
            body_parent: vec![0, 0],
            arm: ArmDesc { base_body: 0, base_world: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], bodies: Vec::new(), qpos_adr: Vec::new(), gripper_base: 0 },
            qpos: Vec::new(),
            geoms: vec![GeomDesc { name: "box".into(), body: 1, pos: [0.0; 3], quat: [1.0, 0.0, 0.0, 0.0], tri_offset: 0, n_tri: 12, specular: 0.5, shininess: 0.5 }],
            cameras,
            znear: 0.02,
            zfar: 10.0,
            frames: vec![frame(0.0), frame(0.08)],
        };
        let scene = Scene { desc, vertices, cam_names: CAMERAS.iter().map(|s| s.to_string()).collect(), linkage: Vec::new() };
        let poses: Vec<&[f64]> = [0, 1, 1].iter().map(|&f| scene.desc.frames[f].as_slice()).collect();
        let render = |(mode, indexed)| {
            let cfg = RenderConfig { width: 48, height: 40, mode, depth: true, readback: true, max_atlas: 100, indexed, lighting: Lighting::MuJoCo, shadow_size: 256, solo: Solo::All };
            Renderer::new(&scene, cfg).unwrap().render(&scene, &poses)
        };
        let a = render((Mode::Instanced, false));
        let lit = a.rgb.iter().filter(|&&v| v > 0).count();
        assert!(lit > a.rgb.len() / 20, "box barely visible: {lit} lit channels");
        for mode in [(Mode::ViewportPerTile, false), (Mode::SubmitPerTile, false), (Mode::ViewportPerTile, true)] {
            let b = render(mode);
            let diff = a.rgb.iter().zip(&b.rgb).filter(|(x, y)| x != y).count();
            assert!(diff * 1000 < a.rgb.len(), "{mode:?}: {diff} of {} channels differ", a.rgb.len());
            let ddiff = a.depth.iter().zip(&b.depth).filter(|(x, y)| (*x - *y).abs() > 1e-4).count();
            assert!(ddiff * 1000 < a.depth.len(), "{mode:?}: {ddiff} depth pixels differ");
        }
        // env 1 and env 2 share frame 1: identical tiles
        assert_eq!(a.rgb_tile(3), a.rgb_tile(6));
        // depth at the wrist tile centre of env 0 is camera distance to the box's near face (0.6 - ~0.1)
        let d = a.depth_tile(0)[20 * 48 + 24];
        assert!(d > 0.4 && d < 0.55, "centre depth {d}");
    }

    /// A shadow map removes exactly the shadow light's diffuse share from the floor in the shadow of a
    /// raised square lit at 45 deg, and changes neither the open floor nor the square itself; the solo terms
    /// add up to the full image; the camera response maps a known value as specified.
    #[test]
    fn shadow_map_solo_terms_and_camera_response() {
        let quad = |z: f32, h: f32, n: f32| -> Vec<[f32; 3]> {
            let c = [[-h, -h, z], [h, -h, z], [h, h, z], [-h, h, z]];
            let t = if n > 0.0 { [0, 1, 2, 0, 2, 3] } else { [0, 2, 1, 0, 3, 2] };
            t.iter().map(|&i| c[i]).collect()
        };
        let mut vertices = Vec::new();
        for p in quad(0.0, 1.0, 1.0) {
            vertices.push(Vertex { pos: p, nrm: [0.0, 0.0, 1.0], col: [0.8; 3], geom: 0 });
        }
        // The square's lift is in its geom pose, so its shadow is right only if the shadow pass reads
        // each vertex's geom index.
        for p in quad(0.0, 0.1, 1.0) {
            vertices.push(Vertex { pos: p, nrm: [0.0, 0.0, 1.0], col: [0.8; 3], geom: 1 });
        }
        let g = |name: &str, off: usize, z: f64| GeomDesc { name: name.into(), body: 0, pos: [0.0, 0.0, z], quat: [1.0, 0.0, 0.0, 0.0], tri_offset: off, n_tri: 2, specular: 0.0, shininess: 0.5 };
        let mut cameras = std::collections::BTreeMap::new();
        for c in CAMERAS {
            cameras.insert(c.to_string(), CamDesc { body: 0, pos: [0.0, 0.0, 2.0], quat: [1.0, 0.0, 0.0, 0.0], fovy: 60.0 });
        }
        let desc = SceneDesc {
            n_bodies: 1,
            lighting: LightingDesc {
                lights: vec![LightDesc { dir: [std::f64::consts::FRAC_1_SQRT_2, 0.0, -std::f64::consts::FRAC_1_SQRT_2], pos: [-1.5, 0.0, 1.5], ambient: [0.0; 3], diffuse: [0.5; 3], specular: [0.0; 3], castshadow: true }],
                headlight: HeadlightDesc { ambient: [0.2; 3], diffuse: [0.0; 3], specular: [0.0; 3], active: true },
                center: [0.0; 3],
                extent: 1.0,
                shadowclip: 1.2,
                shadowsize: 512,
            },
            camera_response: None,
            body_names: vec!["world".into()],
            body_parent: vec![0],
            arm: ArmDesc { base_body: 0, base_world: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], bodies: Vec::new(), qpos_adr: Vec::new(), gripper_base: 0 },
            qpos: Vec::new(),
            geoms: vec![g("floor", 0, 0.0), g("lid", 2, 0.3)],
            cameras,
            znear: 0.02,
            zfar: 10.0,
            frames: vec![vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]],
        };
        let mut scene = Scene { desc, vertices, cam_names: CAMERAS.iter().map(|s| s.to_string()).collect(), linkage: Vec::new() };
        let frame = scene.desc.frames[0].clone();
        let render_with = |scene: &Scene, shadow_size, solo| {
            let cfg = RenderConfig { width: 64, height: 64, mode: Mode::ViewportPerTile, depth: true, readback: true, max_atlas: 256, indexed: true, lighting: Lighting::MuJoCo, shadow_size, solo };
            Renderer::new(scene, cfg).unwrap().render(scene, &[&frame])
        };
        let render = |shadow_size| render_with(&scene, shadow_size, Solo::All);
        let (off, on) = (render(0), render(512));
        // Camera at z = 2 looking down (60 deg): the square (half width 0.1 at z = 0.3) images to pixels
        // 29..35; its shadow falls on the floor at x in [0.2, 0.4], pixel column 37..43.
        let px = |img: &Images, x: usize, y: usize| img.rgb_tile(0)[(y * 64 + x) * 3] as i32;
        let level = |v: f32| (v * 255.0).round() as i32;
        let lit = level(0.8 * 0.2 + 0.8 * 0.5 * std::f32::consts::FRAC_1_SQRT_2);
        let dark = level(0.8 * 0.2);
        assert!((px(&off, 40, 32) - lit).abs() <= 1, "no shadows: floor {} vs {lit}", px(&off, 40, 32));
        assert!((px(&on, 40, 32) - dark).abs() <= 1, "shadowed floor {} vs {dark}", px(&on, 40, 32));
        assert_eq!(px(&on, 4, 32), px(&off, 4, 32), "shadow leaked onto the open floor");
        assert_eq!(px(&on, 32, 32), px(&off, 32, 32), "the square itself is lit in both");
        // Light fitting relies on linearity: ambient + each light rendered alone sum to the full image.
        let parts = [Solo::Ambient, Solo::Light(0), Solo::Light(1)].map(|solo| render_with(&scene, 512, solo));
        for (x, y) in [(40, 32), (4, 32), (32, 32)] {
            let sum: i32 = parts.iter().map(|p| px(p, x, y)).sum();
            assert!((sum - px(&on, x, y)).abs() <= 2, "solo terms sum {sum} vs {} at ({x}, {y})", px(&on, x, y));
        }
        // Camera response: c = gain (Y + s (lin - Y)) + black, then sRGB encoding (grey floor: Y = lin).
        let resp = ResponseDesc { gain: [0.5, 0.5, 0.5], saturation: 1.0, black: [0.01, 0.01, 0.01] };
        scene.desc.camera_response = Some(CAMERAS.iter().map(|c| (c.to_string(), resp.clone())).collect());
        let mapped = render_with(&scene, 512, Solo::All);
        let srgb = |c: f32| if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        let want = level(srgb(0.5 * (0.8 * 0.2) + 0.01));
        assert!((px(&mapped, 40, 32) - want).abs() <= 1, "response {} vs {want}", px(&mapped, 40, 32));
    }

    /// photoreal (/Users/aymeric/Documents/Code/DAVE/photoreal, read only) shares our world frame: its scene
    /// export loads, has the organisers' 54 visible geoms and 3 policy cameras, its right camera is the
    /// organisers' (rc_engine) pose, and ultisim's arm kinematics at the joint state of its first real replay
    /// frame reproduce its MuJoCo body poses; states written by ultisim read back in its format.
    #[test]
    fn photoreal_scene_export_agrees_with_ultisim() {
        let dir = Path::new(PHOTOREAL_SCENE_DIR);
        let p = photoreal::SceneExport::load(dir).unwrap();
        assert_eq!(p.geoms.len(), 54);
        assert_eq!(p.cameras.keys().map(String::as_str).collect::<Vec<_>>(), ["left", "right", "wrist"]);
        let right = &p.cameras["right"];
        assert_eq!((right.body, right.fovy, right.size), (0, 54.9, [640, 360]));
        let want_pos = [1.1099891336610497, -0.21210731081305226, 0.5683986049329177];
        let want_quat = [0.7735647015730857, 0.3323849171247205, 0.23855644186330444, 0.4839511787294826];
        for k in 0..3 {
            assert!((right.pos[k] - want_pos[k]).abs() < 1e-12 && (right.quat[k] - want_quat[k]).abs() < 1e-12);
        }
        let states = photoreal::States::load(&dir.join("states_real.json")).unwrap();
        let q: [f64; 6] = std::array::from_fn(|j| states.source[0].state[j]);
        let base = pose([0.0, 0.0, p.cell.base_z], [1.0, 0.0, 0.0, 0.0]);
        let mut worst: f64 = 0.0;
        for (name, bp) in ultisim::arm::ARM_BODIES.iter().zip(ultisim::arm::arm_body_poses(&q)) {
            let Some(id) = p.body_id(name) else { continue };
            let Some(slot) = states.bodies.iter().position(|&b| b == id) else { continue };
            let m = mul(&base, &arm_m4(&bp));
            for k in 0..3 {
                worst = worst.max((m[k][3] - states.frames[0][slot * 7 + k]).abs());
            }
        }
        assert!(worst < 2e-5, "ultisim arm vs photoreal replay: {worst} m");
        // ultisim states in photoreal's format: same body list, poses read back exactly.
        let frame: Vec<f64> = (0..29 * 7).map(|i| i as f64 * 1e-3).collect();
        let names: Vec<String> = (0..29).map(|b| p.bodies.get(&b.to_string()).cloned().unwrap_or_default()).collect();
        let json = photoreal::states_json(&p, &names, &[frame.as_slice()], &[serde_json::json!({"simulator": "ultisim"})]);
        let back: photoreal::States = serde_json::from_str(&json).unwrap();
        assert_eq!(back.bodies, states.bodies);
        assert_eq!(back.frames[0][7..14], frame[4 * 7..5 * 7]);
    }
}
