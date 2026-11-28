// Batched RGB + linear depth for many environments x cameras into one tiled atlas.
// One instance per tile (env, camera). `rect` maps the tile's NDC into its atlas sub-rectangle
// (identity when the host sets a viewport per tile instead); fragments outside the tile's pixel
// rectangle are discarded, which stands in for per-instance clip planes (naga 24 lacks clip_distances).
// Lighting: the legacy two-light shade, or MuJoCo's lights (headlight + scene lights) with optional shadow maps.
// The colour target holds linear radiance (float); post.wgsl turns it into the 8-bit image (camera model).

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
    flags: u32,          // bit 0: MuJoCo lighting (else the legacy headlight + top light), bit 1: shadows,
                         // bit 2: solo (one term only, for light fitting), bits 8..15: solo term (a light index,
                         // 255: ambient, 254: emission)
    emission: vec4<f32>, // radiance of emissive geoms per unit albedo
};

// One light. info: x = shadow slot (-1: casts no shadow), y = shadow-casting lights per env, z = 1 for the
// headlight (direction follows the camera).
struct Light {
    vp: mat4x4<f32>,     // light view-projection of its shadow map
    dir: vec4<f32>,      // direction the light travels (world)
    ambient: vec4<f32>,
    diffuse: vec4<f32>,
    specular: vec4<f32>,
    info: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> models: array<mat4x4<f32>>;
@group(0) @binding(1) var<storage, read> tiles: array<Tile>;
@group(0) @binding(2) var<uniform> params: Params;
@group(1) @binding(0) var<storage, read> mats: array<vec4<f32>>;   // per geom: specular, shininess, texture layer (-1: none), emissive
@group(1) @binding(1) var<storage, read> lights: array<Light>;
@group(1) @binding(2) var shadow_maps: texture_depth_2d_array;
@group(1) @binding(3) var shadow_cmp: sampler_comparison;
@group(1) @binding(4) var albedo_maps: texture_2d_array<f32>;
@group(1) @binding(5) var albedo_samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) world: vec3<f32>,
    @location(3) depth: f32,
    @location(4) @interpolate(flat) tile: u32,
    @location(5) @interpolate(flat) geom: u32,
    @location(6) uv: vec2<f32>,
};

@vertex
fn vs(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec3<f32>,
      @location(3) g: u32, @location(4) uv: vec2<f32>, @builtin(instance_index) inst: u32) -> VOut {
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
    out.uv = uv;
    return out;
}

struct FOut {
    @location(0) rgba: vec4<f32>,
    @location(1) depth: f32,
};

@fragment
fn fs(v: VOut) -> FOut {
    let t = tiles[v.tile];
    let mat = mats[v.geom];
    // Sampled before any branch (derivatives need uniform control flow).
    let texel = textureSample(albedo_maps, albedo_samp, v.uv, i32(max(mat.z, 0.0))).rgb;
    let albedo = v.col * select(vec3<f32>(1.0), texel, mat.z >= 0.0);
    let solo = (params.flags & 4u) != 0u;
    let solo_idx = (params.flags >> 8u) & 255u;
    if (v.pos.x < t.pix.x || v.pos.x >= t.pix.z || v.pos.y < t.pix.y || v.pos.y >= t.pix.w) {
        discard;
    }
    var n = normalize(v.nrm);
    let to_eye = normalize(t.eye.xyz - v.world);
    var rgb: vec3<f32>;
    if (mat.w > 0.5) {
        rgb = select(vec3<f32>(0.0), albedo * params.emission.xyz, !solo || solo_idx == 254u);
    } else if ((params.flags & 1u) == 0u) {
        let top = normalize(vec3<f32>(0.3, 0.2, 1.0));
        // Legacy: two-sided Lambert, a headlight plus a light from above, and ambient.
        let shade = 0.30 + 0.45 * abs(dot(n, to_eye)) + 0.35 * max(dot(n, top), 0.0);
        rgb = albedo * shade;
    } else {
        // MuJoCo's fixed-function model: per light ambient + diffuse (N.L) + Blinn specular with exponent
        // 128 * shininess; a shadow-casting light keeps only its ambient where its shadow map is occluded.
        if (dot(n, to_eye) < 0.0) {
            n = -n;
        }
        let env = v.tile / params.n_cams;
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
            var lit = 1.0;
            if ((params.flags & 2u) != 0u && l.info.x >= 0.0) {
                let lp = l.vp * vec4<f32>(v.world, 1.0);
                let uv = vec2<f32>(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);
                if (all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) && lp.z <= 1.0) {
                    let layer = i32(env) * i32(l.info.y) + i32(l.info.x);
                    lit = textureSampleCompareLevel(shadow_maps, shadow_cmp, uv, layer, lp.z - 0.0005);
                }
            }
            if (!solo || solo_idx == 255u) {
                rgb = rgb + albedo * l.ambient.xyz;
            }
            if (!solo || solo_idx == i) {
                rgb = rgb + lit * (albedo * l.diffuse.xyz * ndl + l.specular.xyz * mat.x * spec);
            }
        }
    }
    var out: FOut;
    out.rgba = vec4<f32>(rgb, 1.0);
    out.depth = v.depth;
    return out;
}
