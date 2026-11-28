// Batched RGB + linear depth for many environments x cameras into one tiled atlas.
// One instance per tile (env, camera). `rect` maps the tile's NDC into its atlas sub-rectangle
// (identity when the host sets a viewport per tile instead); fragments outside the tile's pixel
// rectangle are discarded, which stands in for per-instance clip planes (naga 24 lacks clip_distances).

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
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> models: array<mat4x4<f32>>;
@group(0) @binding(1) var<storage, read> tiles: array<Tile>;
@group(0) @binding(2) var<uniform> params: Params;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) world: vec3<f32>,
    @location(3) depth: f32,
    @location(4) @interpolate(flat) tile: u32,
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
    let n = normalize(v.nrm);
    let to_eye = normalize(t.eye.xyz - v.world);
    let top = normalize(vec3<f32>(0.3, 0.2, 1.0));
    // Two-sided Lambert: a headlight plus a light from above, and ambient.
    let shade = 0.30 + 0.45 * abs(dot(n, to_eye)) + 0.35 * max(dot(n, top), 0.0);
    var out: FOut;
    out.rgba = vec4<f32>(clamp(v.col * shade, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    out.depth = v.depth;
    return out;
}
