//! Times each model, and a whole tracking frame, on a 1280x720 image.
//!
//!     cargo run --release -p kawarimi-vision --example bench -- [cpu|coreml] [threads]

use std::time::{Duration, Instant};

use kawarimi_vision::hands::palm_roi;
use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::{Accelerator, FaceDetector, HandOptions, HandTracker, ImageView, MaskModel, ModelPaths, PersonMask, PersonSegmenter, PixelFormat};

fn time<F: FnMut()>(label: &str, mut f: F) {
    for _ in 0..20 {
        f();
    }
    let mut samples: Vec<Duration> = (0..200)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed()
        })
        .collect();
    samples.sort();
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    println!("{label:28} median {:6.2} ms   p95 {:6.2} ms   max {:6.2} ms", ms(samples[100]), ms(samples[190]), ms(samples[199]));
}

fn main() {
    let mut args = std::env::args().skip(1);
    let accelerator = match args.next().as_deref() {
        Some("cpu") => Accelerator::Cpu,
        Some("coreml") => Accelerator::CoreMl,
        _ => Accelerator::Auto,
    };
    let threads = args.next().and_then(|t| t.parse().ok()).unwrap_or(1);
    let opts = ModelOptions { accelerator, threads, ..Default::default() };
    println!("accelerator {accelerator:?}, {threads} CPU threads per model");

    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/victory.jpg");
    let img = image::open(data).unwrap().resize_exact(1280, 720, image::imageops::FilterType::Triangle).to_rgba8();
    let view = ImageView::packed(img.as_raw(), 1280, 720, PixelFormat::Rgba8).unwrap();
    let paths = ModelPaths::in_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));

    let t = Instant::now();
    let mut hands = HandTracker::new(&paths, &opts, HandOptions::default()).unwrap();
    let mut faces = FaceDetector::new(&paths, &opts).unwrap();
    let mut segmenter = PersonSegmenter::new(&paths, &opts).unwrap();
    println!("loading all models: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);

    let palms = hands.detect_palms(&view).unwrap();
    assert!(!palms.is_empty(), "no palm in the benchmark image");
    let roi = palm_roi(&palms[0]);
    let mut mask = PersonMask::default();

    time("palm detection", || {
        hands.detect_palms(&view).unwrap();
    });
    time("hand landmarks (one hand)", || {
        hands.landmarks_in(&view, &roi).unwrap();
    });
    time("face detection", || {
        faces.detect(&view).unwrap();
    });
    println!("person mask chosen: {:?}", segmenter.model());
    for model in MaskModel::ALL {
        let mut s = PersonSegmenter::with(&paths, &opts, model).unwrap();
        time(&format!("person mask, {model:?}"), || {
            s.segment_into(&view, &mut mask).unwrap();
        });
    }
    let mut frame = 0.0;
    time("hand tracking frame", || {
        frame += 1.0 / 30.0;
        hands.track(&view, frame).unwrap();
    });
    time("tracking + mask + face", || {
        frame += 1.0 / 30.0;
        hands.track(&view, frame).unwrap();
        segmenter.segment_into(&view, &mut mask).unwrap();
        faces.detect(&view).unwrap();
    });

    // The same work once every 33 ms, as with a 30 fps camera: the CPU idles
    // between frames, which can make each frame slower than back to back.
    for interactive in [false, true] {
        if interactive {
            set_interactive_priority();
        }
        let mut parts: [Vec<f32>; 4] = Default::default();
        let start = Instant::now();
        for i in 0..150u32 {
            frame += 1.0 / 30.0;
            let ms = |t: Instant| t.elapsed().as_secs_f32() * 1000.0;
            let t0 = Instant::now();
            hands.track(&view, frame).unwrap();
            let t1 = Instant::now();
            segmenter.segment_into(&view, &mut mask).unwrap();
            let t2 = Instant::now();
            faces.detect(&view).unwrap();
            parts[0].push(ms(t0) - ms(t1));
            parts[1].push(ms(t1) - ms(t2));
            parts[2].push(ms(t2));
            parts[3].push(ms(t0));
            let next = start + Duration::from_secs_f64((i + 1) as f64 / 30.0);
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
        let spread = |v: &mut Vec<f32>| {
            v.sort_by(f32::total_cmp);
            format!("{:.2}/{:.2}/{:.2}", v[v.len() / 2], v[v.len() * 95 / 100], v[v.len() - 1])
        };
        let [h, m, f, all] = &mut parts;
        println!(
            "paced 30 fps{}: hands {} | mask {} | face {} | all {}  (median/p95/max ms)",
            if interactive { ", interactive QoS" } else { "" },
            spread(h),
            spread(m),
            spread(f),
            spread(all)
        );
    }
}

fn set_interactive_priority() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: changes only the calling thread's scheduling class.
        let r = unsafe { pthread_set_qos_class_self_np(0x21, 0) };
        assert_eq!(r, 0, "pthread_set_qos_class_self_np failed");
    }
}
