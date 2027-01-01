//! Product fixture preparation only: byte crops of existing JPEG/RAW-derived sources.
use super::*;
fn masks() -> (Vec<u8>, Vec<u8>) {
    let mut face = vec![0; 64 * 48 * 4];
    let mut bank = vec![0; 64 * 48 * 68];
    for y in 0..48 { for x in 0..64 {
        let q = y * 64 + x;
        let skin = (7..35).contains(&y) && (4..60).contains(&x);
        let eye = (14..18).contains(&y) && ((8..20).contains(&x) || (39..51).contains(&x));
        let lip = (27..30).contains(&y) && (24..42).contains(&x);
        let teeth = y == 28 && (27..38).contains(&x);
        for (channel, active) in [(0,skin),(3,skin),(7,eye),(8,lip),(9,teeth)] {
            bank[q * 68 + channel] = if active { 255 } else { 0 };
        }
        bank[q * 68 + 15] = if eye {180} else {0};
        bank[q * 68 + 16] = if eye && x % 3 == 0 {200} else {0};
        face[q * 4] = if skin {255} else {0};
        face[q * 4 + 1] = if eye || lip || teeth {255} else {0};
    }}
    (face, bank)
}
fn warp(mode: usize) -> Vec<f32> {
    (0..13).flat_map(|y| (0..17).flat_map(move |x|
        if mode == 11 { [(x as f32 - 8.) * 0.05, (y as f32 - 6.) * -0.04] } else { [0.; 2] })).collect()
}
pub fn setup(backend: &dyn RenderBackend, mode: usize) -> Result<AdjustParams> {
    let (face, bank) = masks();
    backend.set_face_mask_rgba(64, 48, &face)?;
    backend.set_local_mask_bank(64, 48, 68, &bank)?;
    backend.clear_inpaint_patches()?;
    backend.set_warp_field(17, 13, &warp(mode))?;
    let mut p = AdjustParams { hdr_enabled: true, hdr_max_ev: [0.,0.5,1.,3.,5.][mode % 5], ..Default::default() };
    if [2,5,6,8].contains(&mode) { p.face_hl_smooth = 25.; p.face_hl_high = 57.; p.face_hl_low = 41.; }
    if [3,5,7,8].contains(&mode) { p.skin_whiten = 29.; p.skin_ruddy = 17.; }
    if [4,6,7,8].contains(&mode) { p.teeth_white = 37.; p.eye_bright = 19.; p.eye_red = 13.; p.lip_enhance = 23.; }
    if [1,8].contains(&mode) { p.noise_reduction = 17.; p.color_noise = 11.; p.dehaze = 7.; }
    if mode == 9 {
        p.kelvin = 4200.; p.exposure = 0.5; p.lt_mask = 3.; p.lt_semantic = 0.;
        p.lt_exposure = 0.17; p.lt_highlights = -19.; p.whites = 21.; p.shadows = 17.;
    }
    if mode == 10 {
        p.apply_curve = 1.; p.soft_glow = 13.; p.fade = 7.; p.grain_amount = 9.;
        backend.set_curve_points(0, &[(0.,0.),(0.25,0.21),(0.75,0.81),(1.,1.)])?;
    }
    if mode == 11 {
        p.crop.rect = crate::crop::CropRect { x: 0.07, y: 0.11, width: 0.83, height: 0.79 };
        p.crop.flip_h = true; p.exposure = -0.13; p.blemish = 37.;
        backend.replace_inpaint_patches(&[([17,9,9,7], (0..9*7).flat_map(|_| [151,103,79,211]).collect(), true)])?;
    }
    Ok(p)
}
pub const NAMES: [&str; 12] = ["neutral", "s2", "s3", "s4", "s6", "s3-s4", "s3-s6", "s4-s6", "s2-s3-s4-s6", "wb-exposure-local", "curves-glow-grain", "warp-crop-repair"];
