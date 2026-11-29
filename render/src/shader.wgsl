// Batched RGB + linear depth for many environments x cameras into one tiled atlas.
// One instance per tile (env, camera). `rect` maps the tile's NDC into its atlas sub-rectangle
// (identity when the host sets a viewport per tile instead); fragments outside the tile's pixel
// rectangle are discarded, which stands in for per-instance clip planes (naga 24 lacks clip_distances).
// Lighting: MuJoCo's lights (headlight + scene lights), no shadows.
// The colour target holds linear radiance (float); post.wgsl turns it into the 8-bit image.

struct Tile {
    vp: mat4x4<f32>,
    view_z: vec4<f32>,   // third row of the view matrix: view-space z = dot(view_z, world)
    rect: vec4<f32>,     // NDC scale x, scale y, offset x, offset y
    eye: vec4<f32>,      // camera position (xyz)
    pix: vec4<f32>,      // tile pixel rect in the atlas: x0, y0, x1, y1
};

struct Params {
    n_geoms: u32,
    n_cams: u32,
    n_lights: u32,
    flags: u32,          // bit 2: solo (one term only, for light fitting), bits 8..15: solo term (a light index,
                         // 255: ambient, 254: emission)
};

// One light. info.z = 1 for the headlight (direction follows the camera).
struct Light {
    dir: vec4<f32>,      // direction the light travels (world)
    ambient: vec4<f32>,
    diffuse: vec4<f32>,
    specular: vec4<f32>,
    info: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> models: array<mat4x4<f32>>;
@group(0) @binding(1) var<storage, read> tiles: array<Tile>;
@group(0) @binding(2) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read> mats: array<vec4<f32>>;   // per geom: specular, shininess, emission (> 0: unlit, radiance = colour * emission)
@group(1) @binding(1) var<storage, read> lights: array<Light>;
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) world: vec3<f32>,
    @location(3) depth: f32,
    @location(4) @interpolate(flat) tile: u32,
    @location(5) @interpolate(flat) geom: u32,
};

@vertex
fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>,
      @location(3) g: u32, @builtin(instance_index) inst: u32) -> VOut {
    let t = tiles[inst];
    let env = inst / params.n_cams;
    let m = models[env * params.n_geoms + g];
    let world = m * vec4<f32>(p, 1.0);
    let clip = t.vp * world;
    var out: VOut;
    out.pos = vec4<f32>(clip.x * t.rect.x + t.rect.z * clip.w, clip.y * t.rect.y + t.rect.w * clip.w, clip.z, clip.w);
    out.col = c;
    out.nrm = (m * vec4<f32>(n, 0.0)).xyz;
    out.world = world.xyz;
    out.depth = -dot(t.view_z, world);
    out.tile = inst;
    out.geom = g;
    return out;
}

struct FOut {
    @location(0) rgba: vec4<f32>,
    @location(1) depth: f32,
};

@fragment
fn fs(v: VOut) -> FOut {
    let t = tiles[v.tile];
    if (v.pos.x < t.pix.x || v.pos.x >= t.pix.z || v.pos.y < t.pix.y || v.pos.y >= t.pix.w) {
        discard;
    }
    var n = normalize(v.nrm);
    let to_eye = normalize(t.eye.xyz - v.world);
    var rgb: vec3<f32>;
    let mat = mats[v.geom];
    let solo = (params.flags & 4u) != 0u;
    let solo_idx = (params.flags >> 8u) & 255u;
    if (mat.z > 0.0) {
        rgb = select(vec3<f32>(0.0), v.col * mat.z, !solo || solo_idx == 254u);
    } else {
        // MuJoCo's fixed-function model: per light ambient + diffuse (N.L) + Blinn specular with exponent
        // 128 * shininess.
        if (dot(n, to_eye) < 0.0) {
            n = -n;
        }
        rgb = vec3<f32>(0.0);
        for (var i = 0u; i < params.n_lights; i = i + 1u) {
            let l = lights[i];
            var to_light = -l.dir.xyz;
            if (l.info.z > 0.5) {
                to_light = t.view_z.xyz;
            }
            let ndl = max(dot(n, to_light), 0.0);
            let h = normalize(to_light + to_eye);
            let spec = select(0.0, pow(max(dot(n, h), 0.0), max(128.0 * mat.y, 1.0)), ndl > 0.0);
            if (!solo || solo_idx == 255u) {
                rgb = rgb + v.col * l.ambient.xyz;
            }
            if (!solo || solo_idx == i) {
                rgb = rgb + (v.col * l.diffuse.xyz * ndl + l.specular.xyz * mat.x * spec);
            }
        }
    }
    var out: FOut;
    out.rgba = vec4<f32>(rgb, 1.0);
    out.depth = v.depth;
    return out;
}
