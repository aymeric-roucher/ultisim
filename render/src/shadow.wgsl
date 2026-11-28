// Depth-only shadow maps: one layer per (environment, shadow-casting light), drawn from the light with an
// orthographic projection. Instance index = layer = env * n_shadow + light.

struct ShadowParams {
    n_geoms: u32,
    n_shadow: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> models: array<mat4x4<f32>>;
@group(0) @binding(1) var<storage, read> shadow_vp: array<mat4x4<f32>>;
@group(0) @binding(2) var<uniform> params: ShadowParams;

@vertex
fn vs(@location(0) p: vec3<f32>, @location(3) g: u32, @builtin(instance_index) layer: u32) -> @builtin(position) vec4<f32> {
    let env = layer / params.n_shadow;
    let s = layer % params.n_shadow;
    return shadow_vp[s] * (models[env * params.n_geoms + g] * vec4<f32>(p, 1.0));
}
