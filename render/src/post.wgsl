// Radiance atlas -> 8-bit image, one full-screen pass per atlas: clamped linear radiance, or photoreal's camera
// model (camera/apply_camera.py stages 1 to 4): gains with partial auto exposure and grey-world white balance,
// sensor clip, black lift, saturation, sRGB encoding, then the PSF and unsharp mask as one 5x5 kernel on display
// values. `fs_stats` first writes, per tile, the mean radiance over the 12 x 7 grid the auto gains use.

struct Post {
    tiles_x: u32,
    tile_w: u32,
    tile_h: u32,
    first: u32,          // global index of the atlas's first tile
    count: u32,          // tiles drawn in this atlas
    n_cams: u32,
    flags: u32,          // bit 0: camera model, bit 1: auto exposure and white balance, bit 2: optics kernel
    pad: u32,
};

struct Cam {
    gain: vec4<f32>,     // exposure * relative gain * residual gain (rgb)
    tone: vec4<f32>,     // saturation, black, alpha, ref_luma
    wb: vec4<f32>,       // beta_r, beta_b, ref_rg, ref_bg
    kernel: array<vec4<f32>, 7>,   // 5x5 optics kernel, row-major
};

@group(0) @binding(0) var radiance: texture_2d<f32>;
@group(0) @binding(1) var<uniform> post: Post;
@group(1) @binding(0) var<storage, read> cams: array<Cam>;
@group(1) @binding(1) var stats: texture_2d<f32>;

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}

@fragment
fn fs_stats(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let tile = vec2<u32>(pos.xy);
    var sum = vec3<f32>(0.0);
    for (var j = 0u; j < 7u; j = j + 1u) {
        for (var i = 0u; i < 12u; i = i + 1u) {
            let x = tile.x * post.tile_w + u32((f32(i) + 0.5) / 12.0 * f32(post.tile_w));
            let y = tile.y * post.tile_h + u32((f32(j) + 0.5) / 7.0 * f32(post.tile_h));
            sum = sum + textureLoad(radiance, vec2<u32>(x, y), 0).rgb;
        }
    }
    return vec4<f32>(sum / 84.0, 1.0);
}

fn display(px: vec2<i32>, gain: vec3<f32>, tone: vec4<f32>) -> vec3<f32> {
    let l0 = clamp(textureLoad(radiance, px, 0).rgb * gain, vec3<f32>(0.0), vec3<f32>(1.0));
    let l = vec3<f32>(tone.y) + (1.0 - tone.y) * l0;
    let y = dot(l, LUMA);
    let c = clamp(vec3<f32>(y) + tone.x * (l - vec3<f32>(y)), vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_post(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let size = vec2<i32>(i32(post.tile_w), i32(post.tile_h));
    let tile = p / size;
    let local = u32(tile.y) * post.tiles_x + u32(tile.x);
    if (local >= post.count) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    if ((post.flags & 1u) == 0u) {
        return vec4<f32>(clamp(textureLoad(radiance, p, 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    let cam = cams[(post.first + local) % post.n_cams];
    var gain = cam.gain.xyz;
    if ((post.flags & 2u) != 0u) {
        let m = textureLoad(stats, tile, 0).rgb;
        let ae = pow(cam.tone.w / max(dot(m, LUMA), 1e-6), cam.tone.z);
        let rg = max(m.r / max(m.g, 1e-6), 1e-6);
        let bg = max(m.b / max(m.g, 1e-6), 1e-6);
        gain = gain * ae * vec3<f32>(pow(cam.wb.z / rg, cam.wb.x), 1.0, pow(cam.wb.w / bg, cam.wb.y));
    }
    if ((post.flags & 4u) == 0u) {
        return vec4<f32>(display(p, gain, cam.tone), 1.0);
    }
    let lo = tile * size;
    let hi = lo + size - vec2<i32>(1);
    var v = vec3<f32>(0.0);
    for (var k = 0; k < 25; k = k + 1) {
        let q = clamp(p + vec2<i32>(k % 5 - 2, k / 5 - 2), lo, hi);
        v = v + cam.kernel[k / 4][k % 4] * display(q, gain, cam.tone);
    }
    return vec4<f32>(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
