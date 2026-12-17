use anyhow::Result;
use pm_ai::inpaint::LamaInpaint;

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        arguments.len() == 5,
        "用法: lama_debug <model.onnx> <image> <mask> <output.png>"
    );
    let image = image::open(&arguments[2])?.to_rgb8();
    let mask = image::open(&arguments[3])?.to_luma8();
    anyhow::ensure!(
        image.dimensions() == mask.dimensions(),
        "image/mask size mismatch"
    );
    let mut model = LamaInpaint::new(&arguments[1])?;
    let started = std::time::Instant::now();
    let patch = model.infer(&image, &mask)?;
    let elapsed = started.elapsed();
    let mut output = image.clone();
    let mut inside_changed = 0usize;
    let mut inside_pixels = 0usize;
    let mut inside_delta = 0u64;
    let mut outside_changed = 0usize;
    for y in 0..image.height() {
        for x in 0..image.width() {
            let source = image.get_pixel(x, y).0;
            let repair = patch.get_pixel(x, y).0;
            let alpha = repair[3] as f32 / 255.0;
            let mut composed = [0u8; 3];
            for channel in 0..3 {
                composed[channel] = (source[channel] as f32 * (1.0 - alpha)
                    + repair[channel] as f32 * alpha)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            output.put_pixel(x, y, image::Rgb(composed));
            let delta = source
                .iter()
                .zip(composed)
                .map(|(left, right)| (*left as i32 - right as i32).unsigned_abs() as u64)
                .sum::<u64>();
            if mask.get_pixel(x, y)[0] > 0 {
                inside_pixels += 1;
                inside_delta += delta;
                inside_changed += usize::from(delta > 0);
            } else {
                outside_changed += usize::from(delta > 0);
            }
        }
    }
    output.save(&arguments[4])?;
    eprintln!(
        "[lama] {}x{} elapsed={:.3}s inside_changed={}/{} mean_abs_delta={:.3} outside_changed={}",
        image.width(),
        image.height(),
        elapsed.as_secs_f64(),
        inside_changed,
        inside_pixels,
        inside_delta as f64 / (inside_pixels.max(1) * 3) as f64,
        outside_changed
    );
    anyhow::ensure!(outside_changed == 0, "mask outside changed");
    Ok(())
}
