//! Exercise actual picker buttons and asynchronously delivered worker samples. The
//! inspector can rerender or switch tools several times before a reply arrives.
use super::*;
use crate::render::Sample;
use egui::{Event, Modifiers, PointerButton, RawInput};
use serde_json::json;

fn photo_info(raw: bool) -> LoadedPhotoInfo {
    let mut info: LoadedPhotoInfo = serde_json::from_value(json!({
        "path":"picker", "format":if raw {"RAW"} else {"PNG"},
        "width":800, "height":600, "camera":"", "cameraMake":"", "cameraModel":"",
        "isRaw":raw, "lens":"", "iso":"", "aperture":"", "shutter":"", "focal":"",
        "exposureBias":0.
    }))
    .unwrap();
    if raw {
        info.as_shot_wb = Some(vec![5100., 3.]);
        info.wb_presets.push(LoadedWbPreset {
            name: "Daylight".into(),
            label: "日光".into(),
            kelvin: 5400.,
            tint: 0.,
        });
    }
    info
}

fn click_picker(
    ctx: &egui::Context,
    info: &LoadedPhotoInfo,
    p: &mut AdjustParams,
    target: ColorPickTarget,
) {
    let mut picking = false;
    // Global inspector places the RAW eyedropper just left of the preset combo.
    let pos = pos2(
        if info.is_raw && target == ColorPickTarget::WhiteBalance {
            94.
        } else {
            150.
        },
        23.,
    );
    for down in [None, Some(true), Some(false)] {
        let mut events = vec![Event::PointerMoved(pos)];
        if let Some(pressed) = down {
            events.push(Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            });
        }
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(320., 900.))),
            events,
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                if target == ColorPickTarget::WhiteBalance {
                    wb_controls(ui, p, info, &mut picking);
                } else {
                    color::points(ui, p, &mut picking);
                }
            });
        });
    }
    assert!(picking);
    assert_eq!(color_pick_target(ctx), target);
}

#[test]
fn white_balance_picker_waits_for_linear_sample_without_touching_point_colors() {
    let ctx = egui::Context::default();
    crate::icons::install(&ctx);
    let info = photo_info(true);
    let mut photo = PhotoEntry::new("picker.ARW".into());
    photo.params.point_count = 1.;
    photo.params.point_colors[0].hue = 72.;
    let before = photo.params;
    click_picker(
        &ctx,
        &info,
        &mut photo.params,
        ColorPickTarget::WhiteBalance,
    );
    let (reply, sample) = Sample::channel();
    let mut pending = Some(
        PendingColorSample::begin(color_pick_target(&ctx), 7, |linear| {
            assert!(linear);
            Ok(sample)
        })
        .unwrap(),
    );
    set_color_pick_target(&ctx, ColorPickTarget::PointColor);
    for _ in 0..2 {
        let _ = ctx.run(RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.set_width(288.);
                panel(ui, &mut photo, &info, &mut false);
            });
        });
        assert_eq!(
            PendingColorSample::poll(&mut pending, 7, &info, &mut photo.params).unwrap(),
            None
        );
        assert_eq!(photo.params, before);
    }
    // A newly armed Point Color picker must not reinterpret an earlier WB reply.
    click_picker(&ctx, &info, &mut photo.params, ColorPickTarget::PointColor);
    reply.send(Ok([0.52, 0.42, 0.30])).unwrap();
    assert_eq!(
        PendingColorSample::poll(&mut pending, 7, &info, &mut photo.params).unwrap(),
        Some("白平衡吸管")
    );
    let wb = photo.params;
    assert!((2000.0..6500.0).contains(&wb.kelvin));
    assert_eq!(wb.point_count, before.point_count);
    assert_eq!(wb.point_colors, before.point_colors);
    assert!(pending.is_none());

    let (reply, sample) = Sample::channel();
    let mut pending = Some(
        PendingColorSample::begin(color_pick_target(&ctx), 8, |linear| {
            assert!(!linear);
            Ok(sample)
        })
        .unwrap(),
    );
    reply.send(Ok([200., 0.17, 0.62])).unwrap();
    assert_eq!(
        PendingColorSample::poll(&mut pending, 8, &info, &mut photo.params).unwrap(),
        Some("点颜色取样")
    );
    assert_eq!(photo.params.point_count, 2.);
    let pt = photo.params.point_colors[1];
    assert_eq!([pt.hue, pt.chroma, pt.lum], [200., 0.17, 0.62]);
    assert_eq!(photo.params.point_colors[0], wb.point_colors[0]);
    assert_eq!(
        (photo.params.kelvin, photo.params.tint),
        (wb.kelvin, wb.tint)
    );
}

#[test]
fn white_balance_picker_accepts_full_point_palette_and_discards_stale_samples() {
    let ctx = egui::Context::default();
    crate::icons::install(&ctx);
    for raw in [true, false] {
        let info = photo_info(raw);
        let mut p = AdjustParams::default();
        p.point_count = p.point_colors.len() as f32;
        let before = p;
        click_picker(&ctx, &info, &mut p, ColorPickTarget::WhiteBalance);
        for edit in [2, 1] {
            let (reply, sample) = Sample::channel();
            let mut pending = Some(
                PendingColorSample::begin(color_pick_target(&ctx), 1, |_| Ok(sample)).unwrap(),
            );
            reply.send(Ok([0.49, 0.34, 0.22])).unwrap();
            let applied = PendingColorSample::poll(&mut pending, edit, &info, &mut p).unwrap();
            if edit == 2 {
                assert_eq!(applied, None);
                assert_eq!(p, before);
            } else {
                assert_eq!(applied, Some("白平衡吸管"));
                if raw {
                    assert!(p.kelvin > 0. && p.temperature == 0.)
                } else {
                    assert!(p.kelvin == 0. && p.temperature < 0.)
                }
                assert_eq!(p.point_count, before.point_count);
                assert_eq!(p.point_colors, before.point_colors);
            }
            assert!(pending.is_none());
        }
    }
}
