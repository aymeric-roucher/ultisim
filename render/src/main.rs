//! ultisim_render: batched camera rendering bench and image dumps.
//!
//!   ultisim_render first_frame <scene_dir>                     time to first 3-camera 224x224 frame
//!   ultisim_render dump <scene_dir> <out_dir> <w> <h> <frames> [mode] [decimate_cell_m]   PNG + raw f32 depth per tile
//!                                                               (ULTISIM_DUMP_DEPTH=0: no depth files); prints JSON with the render time
//!   ultisim_render bench <scene_dir>                           JSON: scaling with N and ablation
//!   ultisim_render check_arm <scene_dir>                       JSON: ultisim arm poses vs MuJoCo's baked poses
//!   ultisim_render loop <scene_dir> <n_envs> <w> <h> <steps> <hole|leaning>   JSON: physics + 3 cameras every 50 ms
//!   ultisim_render replay <scene_dir> <states.json>             the scene's frames, arm posed by ultisim, as a
//!                                                               photoreal states file (its viewer plays it)
//!
//! Every render poses the arm with ultisim's kinematics (`Scene::ultisim_frame`); MuJoCo's baked poses are
//! used only for the non-arm bodies and as the reference in `check_arm`.

use std::path::Path;
use std::time::Instant;

use ultisim_render::{decimate, write_png, Images, Lighting, Mode, RenderConfig, Renderer, Scene, Solo};

fn parse_mode(s: &str) -> Mode {
    match s {
        "instanced" => Mode::Instanced,
        "viewport" => Mode::ViewportPerTile,
        "submit" => Mode::SubmitPerTile,
        other => panic!("unknown mode {other} (instanced | viewport | submit)"),
    }
}

/// Default lighting: MuJoCo's lights (scaled by benchmarks/real_fit.json at export), no shadow maps unless asked (the fitted default, real_fit.json `shadows` and `ss`, wants `ULTISIM_SHADOW=2048 ULTISIM_SUPERSAMPLE=2`) (`ULTISIM_LIGHTING=legacy|mujoco`,
/// `ULTISIM_SHADOW=<px>` with 0 = off override it, for ablations; `ULTISIM_LIGHT_SOLO=ambient|emission|<i>` renders one
/// light term for fitting).
fn cfg(width: u32, height: u32, mode: Mode, depth: bool, readback: bool) -> RenderConfig {
    let lighting = match std::env::var("ULTISIM_LIGHTING").as_deref() {
        Ok("legacy") => Lighting::Legacy,
        Ok("mujoco") | Err(std::env::VarError::NotPresent) => Lighting::MuJoCo,
        other => panic!("ULTISIM_LIGHTING must be legacy or mujoco, got {other:?}"),
    };
    let shadow_size = match std::env::var("ULTISIM_SHADOW") {
        Ok(v) => v.parse().expect("ULTISIM_SHADOW must be an integer"),
        Err(_) => 0,
    };
    let solo = match std::env::var("ULTISIM_LIGHT_SOLO").as_deref() {
        Err(std::env::VarError::NotPresent) => Solo::All,
        Ok("ambient") => Solo::Ambient,
        Ok("emission") => Solo::Emission,
        Ok(i) => Solo::Light(i.parse().expect("ULTISIM_LIGHT_SOLO must be ambient or a light index")),
        Err(e) => panic!("ULTISIM_LIGHT_SOLO: {e}"),
    };
    RenderConfig { width, height, mode, depth, readback, max_atlas: 4096, indexed: true, lighting, shadow_size, solo }
}

/// The scene, decimated by vertex clustering when `cell_m > 0`.
fn load_scene(dir: &Path, cell_m: f32) -> Scene {
    let mut s = Scene::load(dir).unwrap();
    if cell_m > 0.0 {
        s.vertices = decimate(&s.vertices, cell_m);
    }
    s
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
            let r = Renderer::new(&scene, cfg(224, 224, Mode::ViewportPerTile, true, true)).unwrap();
            let t_init = t_start.elapsed().as_secs_f64();
            let f0 = scene.ultisim_frame(0);
            let img = r.render(&scene, &[&f0]);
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
            let m = args.get(7).map(|s| parse_mode(s)).unwrap_or(Mode::ViewportPerTile);
            let cell: f32 = args.get(8).map(|s| s.parse().unwrap()).unwrap_or(0.0);
            std::fs::create_dir_all(out).unwrap();
            let scene = load_scene(scene_dir, cell);
            // ULTISIM_SUPERSAMPLE=k renders k x k samples per pixel and box-filters them (anti-aliasing).
            let k: u32 = std::env::var("ULTISIM_SUPERSAMPLE").map(|v| v.parse().expect("ULTISIM_SUPERSAMPLE")).unwrap_or(1);
            let r = Renderer::new(&scene, cfg(w * k, h * k, m, true, true)).unwrap();
            let posed: Vec<Vec<f64>> = frames.iter().map(|&f| scene.ultisim_frame(f)).collect();
            let poses: Vec<&[f64]> = posed.iter().map(Vec::as_slice).collect();
            r.render(&scene, &poses);
            // Timed on the second render (pipelines compiled, textures uploaded); includes the readback.
            let t_render = Instant::now();
            let img = r.render(&scene, &poses);
            let render_s = t_render.elapsed().as_secs_f64();
            let write_depth = std::env::var("ULTISIM_DUMP_DEPTH").as_deref() != Ok("0");
            let rgb = if k > 1 { downsample(&img, k as usize) } else { img.rgb.clone() };
            let (wu, hu) = (w as usize, h as usize);
            for (e, f) in frames.iter().enumerate() {
                for (c, name) in scene.cam_names.iter().enumerate() {
                    let t = e * scene.cam_names.len() + c;
                    write_png(&out.join(format!("us_{f}_{name}.png")), wu, hu, &rgb[t * wu * hu * 3..(t + 1) * wu * hu * 3]).unwrap();
                    if write_depth {
                        let depth: Vec<f32> = (0..wu * hu).map(|i| img.depth_tile(t)[(i / wu) * k as usize * img.width + (i % wu) * k as usize]).collect();
                        std::fs::write(out.join(format!("us_{f}_{name}.depth.f32")), bytemuck::cast_slice::<f32, u8>(&depth)).unwrap();
                    }
                }
            }
            println!("{{\"tiles\": {}, \"width\": {w}, \"height\": {h}, \"render_s\": {render_s:.4}, \"images_per_s\": {:.1}, \"adapter\": \"{}\"}}", img.n_tiles, img.n_tiles as f64 / render_s, r.adapter_name);
        }
        "bench" => bench(scene_dir),
        "check_arm" => check_arm(scene_dir),
        "replay" => {
            use ultisim_render::{photoreal, PHOTOREAL_SCENE_DIR};
            let scene = Scene::load(scene_dir).unwrap();
            let p = photoreal::SceneExport::load(Path::new(PHOTOREAL_SCENE_DIR)).unwrap();
            let frames: Vec<Vec<f64>> = (0..scene.desc.frames.len()).map(|f| scene.ultisim_frame(f)).collect();
            let source: Vec<serde_json::Value> = scene
                .desc
                .frame_source
                .iter()
                .map(|s| {
                    let mut s = s.clone();
                    s["simulator"] = "ultisim".into();
                    s
                })
                .collect();
            let json = photoreal::states_json(&p, &scene.desc.body_names, &frames.iter().map(Vec::as_slice).collect::<Vec<_>>(), &source);
            std::fs::write(&args[3], json).unwrap();
            println!("{} frames, {} bodies -> {}", frames.len(), p.moving.len(), args[3]);
        }
        "loop" => {
            let n: usize = args[3].parse().unwrap();
            let (w, h): (u32, u32) = (args[4].parse().unwrap(), args[5].parse().unwrap());
            let steps: usize = args[6].parse().unwrap();
            let physics = args[7].as_str();
            run_loop(scene_dir, n, w, h, steps, physics);
        }
        other => panic!("unknown mode {other}"),
    }
}

const REPEATS: usize = 5;

/// Median seconds per batch render (after 2 warm-up renders) and the last images.
fn time_render(scene: &Scene, c: RenderConfig, frame_ids: &[usize]) -> (f64, Images) {
    let posed: Vec<Vec<f64>> = frame_ids.iter().map(|&f| scene.ultisim_frame(f)).collect();
    let frames: Vec<&[f64]> = posed.iter().map(Vec::as_slice).collect();
    let frames = frames.as_slice();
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
    let fast = cfg(224, 224, Mode::ViewportPerTile, true, true);
    let adapter = Renderer::new(&scene, fast).unwrap().adapter_name.clone();

    // 1. Scaling with N at 224x224, full fast config.
    let mut scaling = Vec::new();
    for &n in &[1usize, 4, 16, 64, 256, 512] {
        let (s, _) = time_render(&scene, fast, &frames_for(n));
        let (s_gpu, _) = time_render(&scene, RenderConfig { readback: false, ..fast }, &frames_for(n));
        scaling.push(format!(
            "{{\"n_envs\": {n}, \"images\": {}, \"batch_s\": {s:.5}, \"images_per_s\": {:.1}, \"env_frames_per_s\": {:.1}, \"gpu_only_images_per_s\": {:.1}}}",
            n * n_cams, (n * n_cams) as f64 / s, n as f64 / s, (n * n_cams) as f64 / s_gpu
        ));
    }

    // 2. Ablation at N = 64 envs, 224x224; accuracy against the reference images.
    let n = 64;
    let fr = frames_for(n);
    let reference = RenderConfig { mode: Mode::SubmitPerTile, indexed: false, ..fast };
    let variants: Vec<(&str, &str, RenderConfig, f32)> = vec![
        ("reference", "triangle soup, one render + copy + wait per (env, camera) image", reference, 0.0),
        ("full_fast", "indexed meshes, all tiles of a 4096^2 atlas in one pass (one draw + viewport per tile), RGB + depth, readback", fast, 0.0),
        ("full_fast_minus_indexed", "remove: indexed vertices -> triangle soup", RenderConfig { indexed: false, ..fast }, 0.0),
        ("full_fast_minus_one_pass", "remove: one pass per atlas -> one submit + readback per image", RenderConfig { mode: Mode::SubmitPerTile, ..fast }, 0.0),
        ("full_fast_instanced_atlas", "swap: one instanced draw for the whole atlas (tile clipping by fragment discard)", RenderConfig { mode: Mode::Instanced, ..fast }, 0.0),
        ("full_fast_no_depth", "drop the depth target (RGB only)", RenderConfig { depth: false, ..fast }, 0.0),
        ("full_fast_no_readback", "GPU only, images stay on the GPU", RenderConfig { readback: false, ..fast }, 0.0),
        ("reference_plus_indexed", "add: indexed vertices", RenderConfig { indexed: true, ..reference }, 0.0),
        ("reference_plus_one_pass", "add: one pass per atlas", RenderConfig { mode: Mode::ViewportPerTile, ..reference }, 0.0),
        ("full_fast_decimate_2mm", "shortcut: vertex-clustering decimation, 2 mm cells", fast, 0.002),
        ("full_fast_decimate_5mm", "shortcut: vertex-clustering decimation, 5 mm cells", fast, 0.005),
    ];
    let mut rows = Vec::new();
    let mut s_ref = f64::NAN;
    let mut img_ref: Option<Images> = None;
    for (label, what, c, cell) in variants {
        let sc = if cell > 0.0 { load_scene(scene_dir, cell) } else { load_scene(scene_dir, 0.0) };
        let (s, img) = time_render(&sc, c, &fr);
        if label == "reference" {
            s_ref = s;
            img_ref = Some(img);
            rows.push(format!(
                "{{\"variant\": \"reference\", \"what\": \"{what}\", \"mode\": \"{:?}\", \"indexed\": false, \"triangles\": {}, \"batch_s\": {s:.5}, \"images_per_s\": {:.1}, \"speedup_vs_reference\": 1.0, \"rgb_mae_levels_vs_reference\": 0.0}}",
                c.mode, sc.vertices.len() / 3, (n * n_cams) as f64 / s
            ));
            continue;
        }
        let r = img_ref.as_ref().unwrap();
        let acc = if c.readback {
            let (mae, psnr) = mae_psnr(&img.rgb, &r.rgb);
            let depth = if c.depth {
                let mut d: Vec<f32> = img.depth.iter().zip(&r.depth).map(|(a, b)| (a - b).abs()).collect();
                let differ = d.iter().filter(|&&x| x > 1e-4).count() as f64 / d.len() as f64;
                d.sort_by(f32::total_cmp);
                format!("\"depth_fraction_pixels_differ_gt_0.1mm\": {differ:.6}, \"depth_p99_abs_diff_mm\": {:.4}", d[d.len() * 99 / 100] * 1e3)
            } else {
                "\"depth_fraction_pixels_differ_gt_0.1mm\": null".into()
            };
            format!(
                "\"rgb_mae_levels_vs_reference\": {mae:.5}, \"rgb_psnr_db_vs_reference\": {}, {depth}",
                if psnr.is_infinite() { "\"inf\"".into() } else { format!("{psnr:.2}") }
            )
        } else {
            "\"rgb_mae_levels_vs_reference\": null".into()
        };
        rows.push(format!(
            "{{\"variant\": \"{label}\", \"what\": \"{what}\", \"mode\": \"{:?}\", \"indexed\": {}, \"triangles\": {}, \"depth\": {}, \"readback\": {}, \"batch_s\": {s:.5}, \"images_per_s\": {:.1}, \"speedup_vs_reference\": {:.2}, {acc}}}",
            c.mode, c.indexed, sc.vertices.len() / 3, c.depth, c.readback, (n * n_cams) as f64 / s, s_ref / s
        ));
    }

    // 3. Resolution (native 16:9 policy frames 640x360 vs reduced), accuracy against the native render
    // box-downsampled to the same size.
    let (s_nat, img_nat) = time_render(&scene, RenderConfig { width: 640, height: 360, ..fast }, &fr);
    let mut res_rows = vec![format!(
        "{{\"width\": 640, \"height\": 360, \"batch_s\": {s_nat:.5}, \"images_per_s\": {:.1}, \"speedup_vs_native\": 1.0, \"rgb_mae_levels_vs_native_downsampled\": 0.0}}",
        (n * n_cams) as f64 / s_nat
    )];
    for k in [2usize, 4] {
        let (w, h) = (640 / k as u32, 360 / k as u32);
        let (s, img) = time_render(&scene, RenderConfig { width: w, height: h, ..fast }, &fr);
        let (mae, psnr) = mae_psnr(&img.rgb, &downsample(&img_nat, k));
        res_rows.push(format!(
            "{{\"width\": {w}, \"height\": {h}, \"batch_s\": {s:.5}, \"images_per_s\": {:.1}, \"speedup_vs_native\": {:.2}, \"rgb_mae_levels_vs_native_downsampled\": {mae:.3}, \"rgb_psnr_db_vs_native_downsampled\": {psnr:.2}}}",
            (n * n_cams) as f64 / s, s_nat / s
        ));
    }
    println!(
        "{{\"adapter\": \"{adapter}\", \"timing\": \"median of {REPEATS} batch renders after 2 warm-ups; includes CPU pose->matrix upload, GPU render, and (when on) readback into tile-major host arrays\", \"scene_triangles\": {}, \"scene_geoms\": {}, \"cameras\": {n_cams}, \"scaling_224x224\": [{}], \"ablation_n_envs\": {n}, \"ablation_224x224\": [{}], \"resolution_n_envs\": {n}, \"resolution\": [{}]}}",
        scene.vertices.len() / 3, scene.desc.geoms.len(), scaling.join(", "), rows.join(", "), res_rows.join(", ")
    );
}

/// Largest position and rotation difference between ultisim-posed and MuJoCo-baked body poses over every
/// frame of the scene: the arm bodies, the gripper linkage and every body (the rest must be untouched).
fn check_arm(scene_dir: &Path) {
    use ultisim_render::body_pose;
    let scene = Scene::load(scene_dir).unwrap();
    let groups: [(&str, Vec<usize>); 3] = [
        ("arm_bodies", scene.desc.arm.bodies.clone()),
        ("gripper_linkage", scene.linkage.clone()),
        ("all_bodies", (0..scene.desc.n_bodies).collect()),
    ];
    let mut rows = Vec::new();
    for (name, bodies) in &groups {
        let (mut dp, mut dr) = (0.0f64, 0.0f64);
        for f in 0..scene.desc.frames.len() {
            let mj = &scene.desc.frames[f];
            let us = scene.ultisim_frame(f);
            for &b in bodies {
                let (a, m) = (body_pose(&us, b), body_pose(mj, b));
                for i in 0..3 {
                    dp = dp.max((a[i][3] - m[i][3]).abs());
                    for j in 0..3 {
                        dr = dr.max((a[i][j] - m[i][j]).abs());
                    }
                }
            }
        }
        rows.push(format!("\"{name}\": {{\"n_bodies\": {}, \"max_pos_diff_mm\": {:.3e}, \"max_rot_entry_diff\": {dr:.3e}}}", bodies.len(), dp * 1e3));
    }
    println!(
        "{{\"frames\": {}, \"what\": \"ultisim arm kinematics vs MuJoCo mj_kinematics poses baked into scene.json (rounded to 1e-7)\", {}}}",
        scene.desc.frames.len(), rows.join(", ")
    );
}

/// One loop for physics and cameras: N World environments (`hole`: part dropped 4.5 mm off-centre into
/// the chamfered hole, the same start for every env, since jittered starts fail in the World about one
/// time in five; `leaning`: bolt leaning on a wall, 5..11 deg past tip-over) on the
/// persistent pool, the arm following a scripted joint motion posed by ultisim's kinematics, and every
/// 50 ms of simulated time the 3 policy cameras of every environment rendered and read back (RGB +
/// depth). The World part is drawn as the scene's `part_bolt`, placed at its baked position.
fn run_loop(scene_dir: &Path, n: usize, w: u32, h: u32, steps: usize, physics: &str) {
    use ultisim::batch::WorldBatch;
    use ultisim::scene::{hole_insertion_world, leaning_bolt_world};
    use ultisim::world::SolverOptions;
    use ultisim_render::{body_pose, mul, pose, write_pose};
    const CONTROL_DT: f64 = 0.05;
    let scene = Scene::load(scene_dir).unwrap();
    let r = Renderer::new(&scene, cfg(w, h, Mode::ViewportPerTile, true, true)).unwrap();
    let opts = SolverOptions::fast();
    let frac = |e: usize| ((e * 7919) % 1000) as f64 / 999.0 * 2.0 - 1.0;
    let make = |e: usize| match physics {
        "hole" => hole_insertion_world(false, [0.0, 0.0], opts),
        "leaning" => leaning_bolt_world(8.0 + 3.0 * frac(e), opts),
        other => panic!("unknown physics {other} (hole | leaning)"),
    };
    let threads = bench_threads();
    let mut batch = WorldBatch::new(make(0), (0..n).map(|e| make(e).snapshot()).collect(), threads, 1, true);
    let part = scene.desc.body_names.iter().position(|s| s == "part_bolt").expect("scene has no part_bolt");
    let base = &scene.desc.frames[0];
    let place = body_pose(base, part);
    let world_origin = pose([place[0][3], place[1][3], place[2][3] - 0.04], [1.0, 0.0, 0.0, 0.0]);
    let q0 = scene.arm_q(0);
    // Warm-up: pipeline and atlas allocation happen on the first render, not in the loop.
    let warm: Vec<&[f64]> = (0..n).map(|_| base.as_slice()).collect();
    r.render(&scene, &warm);
    let (mut phys_s, mut pose_s, mut render_s) = (0.0, 0.0, 0.0);
    let mut lit = 0usize;
    // ULTISIM_STATES_OUT=<path>: environment 0's episode in photoreal's states*.json format (its viewer plays it).
    let states_out = std::env::var("ULTISIM_STATES_OUT").ok();
    let mut env0: Vec<Vec<f64>> = Vec::new();
    let t_all = Instant::now();
    for k in 1..=steps {
        let t0 = Instant::now();
        batch.advance_to(k as f64 * CONTROL_DT);
        let t1 = Instant::now();
        let frames: Vec<Vec<f64>> = (0..n)
            .map(|e| {
                let phase = std::f64::consts::TAU * (k as f64 / 40.0 + e as f64 / n as f64);
                let q: [f64; 6] = std::array::from_fn(|j| q0[j] + 0.2 * (phase + j as f64).sin());
                let mut f = scene.pose_arm(base, &q);
                let x = &batch.states[e].x;
                let mut m = [[0.0; 4]; 4];
                for i in 0..3 {
                    for c in 0..3 {
                        m[i][c] = x[1 + c].0[i];
                    }
                    m[i][3] = x[0].0[i];
                }
                m[3][3] = 1.0;
                write_pose(&mut f, part, &mul(&world_origin, &m));
                f
            })
            .collect();
        let t2 = Instant::now();
        let img = r.render(&scene, &frames.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let t3 = Instant::now();
        lit += img.rgb.iter().filter(|&&v| v > 0).count().min(1);
        if states_out.is_some() {
            env0.push(frames[0].clone());
        }
        phys_s += (t1 - t0).as_secs_f64();
        pose_s += (t2 - t1).as_secs_f64();
        render_s += (t3 - t2).as_secs_f64();
    }
    let wall = t_all.elapsed().as_secs_f64();
    assert_eq!(lit, steps, "a batch rendered black");
    if let Some(path) = states_out {
        use ultisim_render::{photoreal, PHOTOREAL_SCENE_DIR};
        let p = photoreal::SceneExport::load(Path::new(PHOTOREAL_SCENE_DIR)).unwrap();
        let src: Vec<serde_json::Value> = (1..=steps)
            .map(|k| serde_json::json!({"simulator": "ultisim", "physics": physics, "env": 0, "t_s": k as f64 * CONTROL_DT}))
            .collect();
        let json = photoreal::states_json(&p, &scene.desc.body_names, &env0.iter().map(Vec::as_slice).collect::<Vec<_>>(), &src);
        std::fs::write(&path, json).unwrap();
    }
    let world_steps: usize = batch.states.iter().map(|s| s.stats.steps).sum();
    let newton: usize = batch.states.iter().map(|s| s.stats.newton_iters).sum();
    let images = n * steps * scene.cam_names.len();
    println!(
        "{{\"physics\": \"{physics}\", \"n_envs\": {n}, \"width\": {w}, \"height\": {h}, \"control_steps\": {steps}, \"sim_s\": {:.2}, \"threads\": {threads}, \"images\": {images}, \"wall_s\": {wall:.4}, \"images_per_s\": {:.1}, \"env_control_steps_per_s\": {:.1}, \"physics_s\": {phys_s:.4}, \"pose_s\": {pose_s:.4}, \"render_s\": {render_s:.4}, \"world_steps\": {world_steps}, \"newton_iters\": {newton}, \"bytes_per_env\": {}, \"adapter\": \"{}\"}}",
        steps as f64 * CONTROL_DT, images as f64 / wall, (n * steps) as f64 / wall, batch.bytes_per_env(), r.adapter_name
    );
}

/// Worker threads: `ULTISIM_THREADS` when set (so every simulator gets the same explicit CPU count),
/// else every core the OS reports.
fn bench_threads() -> usize {
    match std::env::var("ULTISIM_THREADS") {
        Ok(v) => v.parse().expect("ULTISIM_THREADS must be a positive integer"),
        Err(_) => std::thread::available_parallelism().expect("available_parallelism").get(),
    }
}
