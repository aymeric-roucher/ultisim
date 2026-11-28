//! ultisim_render: batched camera rendering bench and image dumps.
//!
//!   ultisim_render first_frame <scene_dir>                     time to first 3-camera 224x224 frame
//!   ultisim_render dump <scene_dir> <out_dir> <w> <h> <frames> [mode]   PNG + raw f32 depth per tile
//!   ultisim_render bench <scene_dir>                           JSON: scaling with N and ablation

use std::path::Path;
use std::time::Instant;

use ultisim_render::{write_png, Images, Mode, RenderConfig, Renderer, Scene};

fn parse_mode(s: &str) -> Mode {
    match s {
        "instanced" => Mode::Instanced,
        "viewport" => Mode::ViewportPerTile,
        "submit" => Mode::SubmitPerTile,
        other => panic!("unknown mode {other} (instanced | viewport | submit)"),
    }
}

fn cfg(width: u32, height: u32, mode: Mode, depth: bool, readback: bool) -> RenderConfig {
    RenderConfig { width, height, mode, depth, readback, max_atlas: 4096 }
}

fn main() {
    let t_start = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).expect("usage: ultisim_render <first_frame|dump|bench> ...");
    let scene_dir = Path::new(args.get(2).expect("scene dir"));
    match mode {
        "first_frame" => {
            let scene = Scene::load(scene_dir).unwrap();
            let t_load = t_start.elapsed().as_secs_f64();
            let r = Renderer::new(&scene, cfg(224, 224, Mode::Instanced, true, true)).unwrap();
            let t_init = t_start.elapsed().as_secs_f64();
            let img = r.render(&scene, &[0]);
            let t_frame = t_start.elapsed().as_secs_f64();
            assert!(img.rgb.iter().any(|&v| v > 0), "first frame is black");
            println!(
                "{{\"scene_load_s\": {t_load:.4}, \"gpu_init_s\": {:.4}, \"first_frame_s\": {:.4}, \"since_main_s\": {t_frame:.4}, \"adapter\": \"{}\"}}",
                t_init - t_load, t_frame - t_init, r.adapter_name
            );
        }
        "dump" => {
            let out = Path::new(&args[3]);
            let (w, h): (u32, u32) = (args[4].parse().unwrap(), args[5].parse().unwrap());
            let frames: Vec<usize> = args[6].split(',').map(|s| s.parse().unwrap()).collect();
            let m = args.get(7).map(|s| parse_mode(s)).unwrap_or(Mode::Instanced);
            std::fs::create_dir_all(out).unwrap();
            let scene = Scene::load(scene_dir).unwrap();
            let r = Renderer::new(&scene, cfg(w, h, m, true, true)).unwrap();
            let img = r.render(&scene, &frames);
            for (e, f) in frames.iter().enumerate() {
                for (c, name) in scene.cam_names.iter().enumerate() {
                    let t = e * scene.cam_names.len() + c;
                    write_png(&out.join(format!("us_{f}_{name}.png")), w as usize, h as usize, img.rgb_tile(t)).unwrap();
                    let bytes: &[u8] = bytemuck::cast_slice(img.depth_tile(t));
                    std::fs::write(out.join(format!("us_{f}_{name}.depth.f32")), bytes).unwrap();
                }
            }
            println!("{} tiles {w}x{h} -> {}", img.n_tiles, out.display());
        }
        "bench" => bench(scene_dir),
        other => panic!("unknown mode {other}"),
    }
}

const REPEATS: usize = 5;

/// Median seconds per batch render (after 2 warm-up renders) and the last images.
fn time_render(scene: &Scene, c: RenderConfig, frames: &[usize]) -> (f64, Images) {
    let r = Renderer::new(scene, c).unwrap();
    for _ in 0..2 {
        r.render(scene, frames);
    }
    let mut times = Vec::with_capacity(REPEATS);
    let mut last = None;
    for _ in 0..REPEATS {
        let t0 = Instant::now();
        let img = r.render(scene, frames);
        times.push(t0.elapsed().as_secs_f64());
        last = Some(img);
    }
    times.sort_by(f64::total_cmp);
    (times[REPEATS / 2], last.unwrap())
}

fn mae_psnr(a: &[u8], b: &[u8]) -> (f64, f64) {
    let (mut s, mut s2) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let d = *x as f64 - *y as f64;
        s += d.abs();
        s2 += d * d;
    }
    let n = a.len() as f64;
    let mse = s2 / n;
    (s / n, if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0 * 255.0 / mse).log10() })
}

/// Box-downsample tile-major RGB images by an integer factor.
fn downsample(img: &Images, k: usize) -> Vec<u8> {
    let (w, h) = (img.width / k, img.height / k);
    let mut out = vec![0u8; img.n_tiles * w * h * 3];
    for t in 0..img.n_tiles {
        let src = img.rgb_tile(t);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let mut acc = 0u32;
                    for dy in 0..k {
                        for dx in 0..k {
                            acc += src[((y * k + dy) * img.width + x * k + dx) * 3 + c] as u32;
                        }
                    }
                    out[((t * h + y) * w + x) * 3 + c] = ((acc as f64) / (k * k) as f64).round() as u8;
                }
            }
        }
    }
    out
}

fn bench(scene_dir: &Path) {
    let scene = Scene::load(scene_dir).unwrap();
    let n_demo = scene.desc.frames.len().min(64);
    let frames_for = |n: usize| -> Vec<usize> { (0..n).map(|e| e % n_demo).collect() };
    let n_cams = scene.cam_names.len();
    let adapter = Renderer::new(&scene, cfg(8, 8, Mode::Instanced, false, false)).unwrap().adapter_name.clone();

    // 1. Scaling with N at 224x224, full fast config.
    let mut scaling = Vec::new();
    for &n in &[1usize, 4, 16, 64, 256] {
        let (s, _) = time_render(&scene, cfg(224, 224, Mode::Instanced, true, true), &frames_for(n));
        let (s_gpu, _) = time_render(&scene, cfg(224, 224, Mode::Instanced, true, false), &frames_for(n));
        scaling.push(format!(
            "{{\"n_envs\": {n}, \"images\": {}, \"batch_s\": {s:.5}, \"images_per_s\": {:.1}, \"env_steps_per_s\": {:.1}, \"gpu_only_images_per_s\": {:.1}}}",
            n * n_cams, (n * n_cams) as f64 / s, n as f64 / s, (n * n_cams) as f64 / s_gpu
        ));
    }

    // 2. Ablation at N = 64 envs, 224x224 (accuracy: images against the unbatched SubmitPerTile reference).
    let n = 64;
    let fr = frames_for(n);
    let (s_ref, img_ref) = time_render(&scene, cfg(224, 224, Mode::SubmitPerTile, true, true), &fr);
    let variants: Vec<(&str, &str, RenderConfig)> = vec![
        ("reference", "one render + copy + wait per (env, camera) image", cfg(224, 224, Mode::SubmitPerTile, true, true)),
        ("full_fast", "one instanced draw per 4096^2 atlas, RGB + depth, readback", cfg(224, 224, Mode::Instanced, true, true)),
        ("full_fast_minus_instancing", "remove: one draw per tile with a viewport (same pass)", cfg(224, 224, Mode::ViewportPerTile, true, true)),
        ("full_fast_minus_atlas", "remove: one submit + readback per tile (= reference)", cfg(224, 224, Mode::SubmitPerTile, true, true)),
        ("full_fast_no_depth", "drop the depth target (RGB only)", cfg(224, 224, Mode::Instanced, false, true)),
        ("full_fast_no_readback", "GPU only, images stay on the GPU", cfg(224, 224, Mode::Instanced, true, false)),
        ("reference_plus_viewport_batching", "add: all tiles in one pass, one draw per tile", cfg(224, 224, Mode::ViewportPerTile, true, true)),
    ];
    let mut rows = Vec::new();
    for (label, what, c) in variants {
        let (s, img) = time_render(&scene, c, &fr);
        let acc = if c.readback {
            let (mae, psnr) = mae_psnr(&img.rgb, &img_ref.rgb);
            let dmax = if c.depth {
                img.depth.iter().zip(&img_ref.depth).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) as f64
            } else {
                f64::NAN
            };
            format!(
                "\"rgb_mae_levels_vs_reference\": {mae:.5}, \"rgb_psnr_db_vs_reference\": {}, \"depth_max_abs_diff_m_vs_reference\": {}",
                if psnr.is_infinite() { "\"inf\"".into() } else { format!("{psnr:.2}") },
                if dmax.is_nan() { "null".into() } else { format!("{dmax:.6}") }
            )
        } else {
            "\"rgb_mae_levels_vs_reference\": null".into()
        };
        rows.push(format!(
            "{{\"variant\": \"{label}\", \"what\": \"{what}\", \"mode\": \"{:?}\", \"width\": {}, \"height\": {}, \"depth\": {}, \"readback\": {}, \"batch_s\": {s:.5}, \"images_per_s\": {:.1}, \"speedup_vs_reference\": {:.2}, {acc}}}",
            c.mode, c.width, c.height, c.depth, c.readback, (n * n_cams) as f64 / s, s_ref / s
        ));
    }

    // 3. Resolution ablation (native 16:9 policy frames 640x360 vs reduced), accuracy against the
    // native render box-downsampled to the same size.
    let (s_nat, img_nat) = time_render(&scene, cfg(640, 360, Mode::Instanced, true, true), &fr);
    let mut res_rows = vec![format!(
        "{{\"width\": 640, \"height\": 360, \"batch_s\": {s_nat:.5}, \"images_per_s\": {:.1}, \"speedup_vs_native\": 1.0, \"rgb_mae_levels_vs_native_downsampled\": 0.0}}",
        (n * n_cams) as f64 / s_nat
    )];
    for k in [2usize, 4] {
        let (w, h) = (640 / k as u32, 360 / k as u32);
        let (s, img) = time_render(&scene, cfg(w, h, Mode::Instanced, true, true), &fr);
        let (mae, psnr) = mae_psnr(&img.rgb, &downsample(&img_nat, k));
        res_rows.push(format!(
            "{{\"width\": {w}, \"height\": {h}, \"batch_s\": {s:.5}, \"images_per_s\": {:.1}, \"speedup_vs_native\": {:.2}, \"rgb_mae_levels_vs_native_downsampled\": {mae:.3}, \"rgb_psnr_db_vs_native_downsampled\": {psnr:.2}}}",
            (n * n_cams) as f64 / s, s_nat / s
        ));
    }
    println!(
        "{{\"adapter\": \"{adapter}\", \"timing\": \"median of {REPEATS} batch renders after 2 warm-ups; includes CPU pose->matrix upload, GPU render, and (when on) readback into tile-major host arrays\", \"scene_triangles\": {}, \"scene_geoms\": {}, \"cameras\": {n_cams}, \"scaling_224x224\": [{}], \"ablation_n_envs\": {n}, \"ablation_224x224\": [{}], \"resolution_ablation_n_envs\": {n}, \"resolution\": [{}]}}",
        scene.vertices.len() / 3, scene.desc.geoms.len(), scaling.join(", "), rows.join(", "), res_rows.join(", ")
    );
}
