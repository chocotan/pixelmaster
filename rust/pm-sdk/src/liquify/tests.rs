use super::*;

#[test]
fn liquify_set_compare_is_transient_and_releases_exactly() {
    let (w, h) = (64, 48);
    let mut st = LiquifyState::default();
    st.begin_session(w, h);
    st.begin_stroke(w, h);
    st.apply_dab(w, h, &LiquifyDab {
        mode: LiquifyBrushMode::Push, x: 0.5, y: 0.5, dx: 0.1, dy: -0.03,
        radius: 0.3, pressure: 0.9, rate: 0.8, density: 0.25, direction: 1.0, pin_edges: true,
    });
    let image = checkerboard(w, h);
    let saved = st.export_state_json().unwrap();
    let rendered = st.warp_rgba_full(&image, w, h, true);
    let grid = st.export_warp_grid(512).unwrap();
    let history = (st.undo_stack.len(), st.redo_stack.len());
    let revision = st.revision();
    st.set_compare(true);
    assert!(!st.is_active());
    assert_eq!(st.revision(), revision + 1);
    assert_eq!(st.warp_rgba_full(&image, w, h, true), image);
    assert!(st.export_warp_grid(512).unwrap().2.iter().all(|v| *v == 0.0));
    assert_eq!(st.max_displacement_uv(), (0.0, 0.0));
    assert_eq!(st.export_state_json().as_deref(), Some(saved.as_str()));
    st.set_compare(true);
    assert_eq!(st.revision(), revision + 1);
    assert_eq!((st.undo_stack.len(), st.redo_stack.len()), history);
    st.set_compare(false);
    assert!(st.is_active());
    assert_eq!(st.warp_rgba_full(&image, w, h, true), rendered);
    assert_eq!(st.export_warp_grid(512).unwrap(), grid);
    assert_eq!(st.export_state_json().as_deref(), Some(saved.as_str()));
    assert!(st.undo());
    assert!(!st.is_active());
    assert!(st.redo());
    assert_eq!(st.warp_rgba_full(&image, w, h, true), rendered);
}

#[test]
fn liquify_compare_never_survives_commit_cancel_begin_or_import() {
    let (w, h) = (32, 48);
    let dab = LiquifyDab {
        mode: LiquifyBrushMode::Push, x: 0.5, y: 0.5, dx: 0.08, dy: 0.0,
        radius: 0.3, pressure: 1.0, rate: 1.0, density: 0.25, direction: 1.0, pin_edges: false,
    };
    let mut st = LiquifyState::default();
    st.begin_session(w, h);
    st.apply_dab(w, h, &dab);
    st.set_compare(true);
    st.commit_session();
    assert!(!st.compare_held);
    assert!(st.is_active());
    let saved = st.export_state_json().unwrap();
    let grid = st.export_warp_grid(512).unwrap();
    st.begin_session(w, h);
    st.apply_dab(w, h, &dab);
    st.set_compare(true);
    assert!(st.cancel_session());
    assert!(!st.compare_held);
    assert_eq!(st.export_state_json().as_deref(), Some(saved.as_str()));
    assert_eq!(st.export_warp_grid(512).unwrap(), grid);
    st.set_compare(true);
    assert!(!st.cancel_session());
    assert!(!st.compare_held);
    st.set_compare(true);
    st.begin_session(w, h);
    assert!(!st.compare_held);
    st.set_compare(true);
    st.import_state_json(w, h, Some(&saved)).unwrap();
    assert!(!st.compare_held);
    assert_eq!(st.export_warp_grid(512).unwrap(), grid);
}

#[test]
fn liquify_saved_fields_preserve_mask_operations_scale_and_pin_edges() {
    let (w, h) = (32, 48);
    let mut st = LiquifyState::default();
    st.begin_session(w, h);
    st.apply_dab(w, h, &LiquifyDab {
        mode: LiquifyBrushMode::Push, x: 0.5, y: 0.5, dx: 0.1, dy: 0.02,
        radius: 0.4, pressure: 1.0, rate: 1.0, density: 0.25, direction: 1.0, pin_edges: false,
    });
    st.freeze_from_mask(w, h, &[0, 255, 32, 180], 2, 2, false);
    let before_scale = st.dx.clone();
    st.set_compare(true);
    st.scale_warp(0.5);
    st.set_compare(false);
    assert_eq!(st.dx, before_scale.iter().map(|v| v * 0.5).collect::<Vec<_>>());
    st.invert_freeze(w, h);
    st.set_pin_edges(true);
    for clear_freeze in [false, true] {
        if clear_freeze { st.clear_freeze(); }
        let saved = st.export_state_json().unwrap();
        let mut restored = LiquifyState::default();
        restored.import_state_json(w, h, Some(&saved)).unwrap();
        assert_eq!(restored.dx, st.dx);
        assert_eq!(restored.dy, st.dy);
        assert_eq!(restored.freeze, st.freeze);
        assert_eq!(restored.pin_edges(), st.pin_edges());
        assert_eq!(restored.export_state_json(), Some(saved));
    }
    st.clear(); st.set_pin_edges(true);
    let saved = st.export_state_json().expect("pin-only state must persist");
    let mut restored = LiquifyState::default();
    restored.import_state_json(w, h, Some(&saved)).unwrap();
    assert!(restored.pin_edges()); assert!(!restored.is_active()); assert!(!restored.has_freeze_mask());
}

#[test]
fn liquify_cross_photo_fields_use_pixel_centers_and_invalid_import_is_atomic() {
    let mut st = LiquifyState::default();
    st.reset_for_source(8, 12);
    for y in 0..12 {
        for x in 0..8 {
            let i = y * 8 + x;
            let u = (x as f32 + 0.5) / 8.0; let v = (y as f32 + 0.5) / 12.0;
            st.dx[i] = 0.03 * u; st.dy[i] = -0.02 * v; st.freeze[i] = 0.2 * u + 0.6 * v;
        }
    }
    st.dirty = true; st.has_freeze = true;
    let saved = st.export_state_json().unwrap();
    let mut restored = LiquifyState::default();
    restored.import_state_json(16, 6, Some(&saved)).unwrap();
    for y in 0..6 {
        for x in 0..16 {
            let i = y * 16 + x;
            let u = ((x as f32 + 0.5) / 16.0).clamp(0.5 / 8.0, 7.5 / 8.0);
            let v = ((y as f32 + 0.5) / 6.0).clamp(0.5 / 12.0, 11.5 / 12.0);
            assert!((restored.dx[i] - 0.03 * u).abs() < 1e-7);
            assert!((restored.dy[i] + 0.02 * v).abs() < 1e-7);
            assert!((restored.freeze[i] - (0.2 * u + 0.6 * v)).abs() < 1e-7);
        }
    }
    let baseline = restored.export_state_json().unwrap();
    let value: serde_json::Value = serde_json::from_str(&saved).unwrap();
    for (key, bad) in [("width", serde_json::json!(1025)), ("height", serde_json::json!(0)),
        ("data", serde_json::json!("")), ("data", serde_json::json!("!!!"))] {
        let mut invalid = value.clone(); invalid[key] = bad;
        assert!(restored.import_state_json(16, 6, Some(&invalid.to_string())).is_err());
        assert_eq!(restored.export_state_json().as_deref(), Some(baseline.as_str()));
    }
    assert!(restored.import_state_json(16, 6, Some(r#"{"version":1,"dabs":[]}"#))
        .unwrap_err().to_string().contains("unsupported liquify saved-state version"));
    assert!(restored.import_state_json(16, 6, Some("invalid json")).is_err());
    assert_eq!(restored.export_state_json().as_deref(), Some(baseline.as_str()));
}

    fn checkerboard(w: u32, h: u32) -> Vec<u8> {
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if ((x / 8) + (y / 8)) % 2 == 0 { 220 } else { 40 };
                let off = ((y * w + x) * 4) as usize;
                rgba[off..off + 4].copy_from_slice(&[v, (x % 256) as u8, (y % 256) as u8, 255]);
            }
        }
        rgba
    }

    #[test]
    fn liquify_modes_freeze_reconstruct_undo_and_cancel() {
        let w = 128;
        let h = 128;
        let img = checkerboard(w, h);
        let mut st = LiquifyState::default();
        st.begin_session(w, h);
        assert!(!st.is_active());
        assert_eq!(st.warp_rgba_full(&img, w, h, true), img);

        // Freeze left half center
        st.begin_stroke(w, h);
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::Freeze,
                x: 0.25,
                y: 0.5,
                dx: 0.0,
                dy: 0.0,
                radius: 0.15,
                pressure: 1.0,
                rate: 1.0,
                density: 0.25,
                direction: 1.0,
                pin_edges: false,
            },
        );
        assert!(st.has_freeze_mask());
        assert!(st.freeze_overlay_rgba().is_some());

        // Push on frozen area should produce minimal displacement compared to unfrozen push
        st.begin_stroke(w, h);
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::Push,
                x: 0.5,
                y: 0.5,
                dx: 0.08,
                dy: 0.0,
                radius: 0.2,
                pressure: 0.9,
                rate: 0.8,
                density: 0.25,
                direction: 1.0,
                pin_edges: true,
            },
        );
        assert!(st.is_active());
        let warped = st.warp_rgba_full(&img, w, h, true);
        assert_ne!(warped, img, "Push stroke must visibly warp pixels");

        // Bloat, Pucker, Twirl all execute cleanly and keep finite values
        for mode in [
            LiquifyBrushMode::Bloat,
            LiquifyBrushMode::Pucker,
            LiquifyBrushMode::Twirl,
            LiquifyBrushMode::Smooth,
            LiquifyBrushMode::Reconstruct,
        ] {
            st.apply_dab(
                w,
                h,
                &LiquifyDab {
                    mode,
                    x: 0.55,
                    y: 0.5,
                    dx: 0.0,
                    dy: 0.0,
                    radius: 0.15,
                    pressure: 0.8,
                    rate: 0.7,
                    density: 0.5,
                    direction: 1.0,
                    pin_edges: true,
                },
            );
        }
        assert!(st.dx.iter().all(|v| v.is_finite()));
        assert!(st.dy.iter().all(|v| v.is_finite()));

        // Undo restores previous state, Cancel restores full pre-session clean state
        assert!(st.undo());
        assert!(st.redo());
        assert!(st.cancel_session());
        assert!(!st.is_active());
        assert!(!st.has_freeze_mask());
    }

    #[test]
    fn liquify_export_import_roundtrip_and_padded_region_parity() {
        let w = 160;
        let h = 160;
        let img = checkerboard(w, h);
        let mut st = LiquifyState::default();
        st.begin_session(w, h);
        st.begin_stroke(w, h);
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::Freeze,
                x: 0.2,
                y: 0.2,
                dx: 0.0,
                dy: 0.0,
                radius: 0.12,
                pressure: 0.9,
                rate: 0.8,
                density: 0.25,
                direction: 1.0,
                pin_edges: true,
            },
        );
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::Push,
                x: 0.5,
                y: 0.5,
                dx: 0.09,
                dy: -0.04,
                radius: 0.22,
                pressure: 0.85,
                rate: 0.8,
                density: 0.25,
                direction: 1.0,
                pin_edges: true,
            },
        );
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::Bloat,
                x: 0.52,
                y: 0.48,
                dx: 0.0,
                dy: 0.0,
                radius: 0.16,
                pressure: 0.7,
                rate: 0.7,
                density: 0.5,
                direction: 1.0,
                pin_edges: true,
            },
        );
        let full_warped = st.warp_rgba_full(&img, w, h, true);
        let exported = st.export_state_json().expect("non-empty liquify export");

        let mut restored = LiquifyState::default();
        restored
            .import_state_json(w, h, Some(&exported))
            .expect("import liquify state");
        assert!(restored.is_active());
        assert!(restored.has_freeze_mask());
        let restored_warped = restored.warp_rgba_full(&img, w, h, true);
        assert_eq!(
            full_warped, restored_warped,
            "export/import round-trip must produce bit-identical warp output"
        );

        // Verify padded region warp on an interior tile matches full-frame warp bit-for-bit!
        let (max_du, max_dv) = restored.max_displacement_uv();
        assert!(max_du > 0.005);
        let pad_x = ((max_du * w as f32).ceil() as u32 + 4).min(64);
        let pad_y = ((max_dv * h as f32).ceil() as u32 + 4).min(64);
        let (ox, oy, rw, rh) = (48u32, 48u32, 64u32, 64u32);
        let fx0 = ox.saturating_sub(pad_x);
        let fy0 = oy.saturating_sub(pad_y);
        let fx1 = (ox + rw + pad_x).min(w);
        let fy1 = (oy + rh + pad_y).min(h);
        let fw = fx1 - fx0;
        let fh = fy1 - fy0;
        let mut padded_src = vec![0u8; (fw * fh * 4) as usize];
        for row in 0..fh {
            let s0 = (((fy0 + row) * w + fx0) * 4) as usize;
            let d0 = (row * fw * 4) as usize;
            padded_src[d0..d0 + (fw * 4) as usize]
                .copy_from_slice(&img[s0..s0 + (fw * 4) as usize]);
        }
        let padded_warped =
            restored.warp_rgba_region(&padded_src, fw, fh, fx0, fy0, w, h, true);
        let dx0 = ox - fx0;
        let dy0 = oy - fy0;
        for row in 0..rh {
            let tile_s = (((dy0 + row) * fw + dx0) * 4) as usize;
            let full_s = (((oy + row) * w + ox) * 4) as usize;
            assert_eq!(
                &padded_warped[tile_s..tile_s + (rw * 4) as usize],
                &full_warped[full_s..full_s + (rw * 4) as usize],
                "padded tile row {row} must match full-frame warp bit-for-bit"
            );
        }
    }

    #[test]
    fn liquify_warp_grid_freeze_mask_clear_freeze_and_push_left() {
        let (w, h) = (160u32, 120u32);
        let mut st = LiquifyState::default();
        st.begin_session(w, h);

        // Freeze left half via external AI mask
        let mut ai_mask = vec![0u8; 40 * 30];
        for y in 0..30 {
            for x in 0..20 {
                ai_mask[y * 40 + x] = 255;
            }
        }
        assert!(st.freeze_from_mask(w, h, &ai_mask, 40, 30, false));
        assert!(st.has_freeze_mask());

        // PushLeft stroke moving down (+dy) should push pixels horizontally on unfrozen right side
        st.begin_stroke(w, h);
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::PushLeft,
                x: 0.75,
                y: 0.5,
                dx: 0.0,
                dy: 0.08,
                radius: 0.18,
                pressure: 0.9,
                rate: 0.8,
                density: 0.25,
                direction: 1.0,
                pin_edges: false,
            },
        );
        // Push on frozen left half must stay near zero
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::Push,
                x: 0.2,
                y: 0.5,
                dx: 0.08,
                dy: 0.0,
                radius: 0.12,
                pressure: 1.0,
                rate: 1.0,
                density: 0.25,
                direction: 1.0,
                pin_edges: false,
            },
        );

        let (gw, gh, grid) = st.export_warp_grid(64).expect("warp grid");
        assert!(gw <= 64 && gh <= 64 && grid.len() == (gw * gh * 2) as usize);
        // Right side (x ~ 0.75, y ~ 0.5) must have visible horizontal displacement
        let rx = ((gw as f32) * 0.75) as usize;
        let ry = (gh / 2) as usize;
        let r_off = (ry * gw as usize + rx) * 2;
        assert!(
            grid[r_off].abs() > 0.005,
            "PushLeft moving vertically must displace horizontally, got du={}",
            grid[r_off]
        );
        // Frozen left side (x ~ 0.2, y ~ 0.5) must remain frozen (~0 displacement)
        let lx = ((gw as f32) * 0.2) as usize;
        let l_off = (ry * gw as usize + lx) * 2;
        assert!(
            grid[l_off].abs() < 1e-4 && grid[l_off + 1].abs() < 1e-4,
            "AI-frozen left half must stay pinned, got ({}, {})",
            grid[l_off],
            grid[l_off + 1]
        );

        // clear_freeze must remove freeze mask while preserving the warp field
        st.clear_freeze();
        assert!(!st.has_freeze_mask());
        assert!(st.is_active());
    }

    #[test]
    fn liquify_push_left_aspect_ratio_symmetry_on_portrait() {
        let (w, h) = (120u32, 180u32); // 2:3 portrait
        let mut st_vert = LiquifyState::default();
        st_vert.begin_session(w, h);
        st_vert.begin_stroke(w, h);
        // Move vertically by 18 pixels => dy = 18 / 180 = 0.10
        st_vert.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::PushLeft,
                x: 0.5,
                y: 0.5,
                dx: 0.0,
                dy: 0.10,
                radius: 0.2,
                pressure: 0.8,
                rate: 0.8,
                density: 0.25,
                direction: 1.0,
                pin_edges: false,
            },
        );
        let (gw, gh, grid_v) = st_vert.export_warp_grid(256).expect("vert grid");
        let cx = (gw / 2) as usize;
        let cy = (gh / 2) as usize;
        let disp_px_from_vert = grid_v[(cy * gw as usize + cx) * 2].abs() * w as f32;

        let mut st_horiz = LiquifyState::default();
        st_horiz.begin_session(w, h);
        st_horiz.begin_stroke(w, h);
        // Move horizontally by identical 18 pixels => dx = 18 / 120 = 0.15
        st_horiz.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::PushLeft,
                x: 0.5,
                y: 0.5,
                dx: 0.15,
                dy: 0.0,
                radius: 0.2,
                pressure: 0.8,
                rate: 0.8,
                density: 0.25,
                direction: 1.0,
                pin_edges: false,
            },
        );
        let (_, _, grid_h) = st_horiz.export_warp_grid(256).expect("horiz grid");
        let disp_px_from_horiz = grid_h[(cy * gw as usize + cx) * 2 + 1].abs() * h as f32;

        assert!(
            disp_px_from_vert > 2.0 && disp_px_from_horiz > 2.0,
            "PushLeft must produce clear displacement: vert={disp_px_from_vert}, horiz={disp_px_from_horiz}"
        );
        let ratio = disp_px_from_vert / disp_px_from_horiz;
        assert!(
            (ratio - 1.0).abs() < 0.12,
            "PushLeft physical pixel displacement must be aspect-ratio symmetric on portrait (ratio={ratio:.3}, vert={disp_px_from_vert:.3}, horiz={disp_px_from_horiz:.3})"
        );
    }

    #[test]
    fn liquify_invert_freeze_scale_warp_and_hd_grid() {
        let (w, h) = (600u32, 400u32);
        let mut st = LiquifyState::default();
        st.begin_session(w, h);

        // Freeze left half
        let mut mask = vec![0u8; 40 * 30];
        for y in 0..30 {
            for x in 0..20 {
                mask[y * 40 + x] = 255;
            }
        }
        assert!(st.freeze_from_mask(w, h, &mask, 40, 30, false));
        let (fw, fh) = st.field_dimensions();
        assert_eq!(fw, 600);
        assert!(fh > 300);
        // Left frozen (0.0), right unfrozen (1.0)
        assert!(st.freeze[(fh as usize / 2) * fw as usize + (fw as usize / 4)] < 0.05);
        assert!(st.freeze[(fh as usize / 2) * fw as usize + (fw as usize * 3 / 4)] > 0.95);

        // Invert freeze -> left unfrozen, right frozen
        st.invert_freeze(w, h);
        assert!(st.has_freeze_mask());
        assert!(st.freeze[(fh as usize / 2) * fw as usize + (fw as usize / 4)] > 0.95);
        assert!(st.freeze[(fh as usize / 2) * fw as usize + (fw as usize * 3 / 4)] < 0.05);
        assert!(st.undo());
        assert!(st.freeze[(fh as usize / 2) * fw as usize + (fw as usize / 4)] < 0.05);

        // Push and test scale_warp + high-res 384 export grid
        st.clear_freeze();
        st.begin_stroke(w, h);
        st.apply_dab(
            w,
            h,
            &LiquifyDab {
                mode: LiquifyBrushMode::Push,
                x: 0.5,
                y: 0.5,
                dx: 0.08,
                dy: 0.02,
                radius: 0.2,
                pressure: 0.9,
                rate: 0.8,
                density: 0.25,
                direction: 1.0,
                pin_edges: false,
            },
        );
        let (gw, gh, _) = st.export_warp_grid(384).expect("384px warp grid");
        assert_eq!(gw, 384, "export_warp_grid(384) must exceed the legacy 256 cap");
        assert!(gh > 240);

        let (before_du, _) = st.max_displacement_uv();
        assert!(before_du > 0.01);
        st.scale_warp(0.5);
        let (half_du, _) = st.max_displacement_uv();
        assert!(
            ((half_du / before_du) - 0.5).abs() < 0.02,
            "scale_warp(0.5) must halve displacement: before={before_du}, after={half_du}"
        );
        assert!(st.undo());
        let (restored_du, _) = st.max_displacement_uv();
        assert!((restored_du - before_du).abs() < 1e-5);
    }
