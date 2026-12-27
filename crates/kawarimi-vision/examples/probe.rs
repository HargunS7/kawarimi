//! Prints palm detections and landmark scores for one image.
use kawarimi_vision::hands::palm_roi;
use kawarimi_vision::model::ModelOptions;
use kawarimi_vision::{Accelerator, HandOptions, HandTracker, ImageView, ModelPaths, PixelFormat};

fn main() {
    let path = std::env::args().nth(1).expect("image path");
    let img = image::open(&path).unwrap().to_rgb8();
    let view = ImageView::packed(img.as_raw(), img.width(), img.height(), PixelFormat::Rgb8).unwrap();
    let models = ModelPaths::in_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
    let opts = ModelOptions { accelerator: Accelerator::Cpu, ..Default::default() };
    let mut t = HandTracker::new(&models, &opts, HandOptions { max_hands: 10, min_detection: 0.3, ..Default::default() }).unwrap();
    for p in t.detect_palms(&view).unwrap() {
        let roi = palm_roi(&p);
        let h = t.landmarks_in(&view, &roi).unwrap();
        println!("palm {:.3} box ({:.0},{:.0})-({:.0},{:.0}) -> presence {:.4} handed {:?} {:.3}", p.score, p.xmin, p.ymin, p.xmax, p.ymax, h.presence, h.handedness, h.handedness_score);
    }
}
