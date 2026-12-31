use super::*;


    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn bounded_export_resolves_automatic_source_globally_without_preview() {
        let (w, h) = (1024, 512);
        let mut source = [128, 128, 128, 255].repeat((w * h) as usize);
        for y in 236..278 { for x in 334..376 { let i = ((y * w + x) * 4) as usize; source[i..i + 3].fill(0); } }
        let stroke = RepairStroke { mode: RepairMode::Stamp, blend_mode: CloneBlendMode::Normal,
            points: vec![[0.25, 0.5]], radius: 0.04, feather: 0., opacity: 1., source_offset: None };
        let mut full_state = RepairState::default(); full_state.push_stroke(stroke.clone(), None);
        let mut full = source.clone(); full_state.apply_full(&mut full, w, h);
        let mut state = RepairState::default(); state.push_stroke(stroke, None);
        let before = state.export_state_json();
        let tools = crate::session_state::ManualToolsState { repair: state, ..Default::default() };
        let mut raster = crate::bounded_export::manual::MemoryRaster { width: w, height: h, pixels: source };
        let host = pm_engine::backend::raw_owned::RawHostBudget::new(64 << 20);
        crate::bounded_export::manual::apply(&tools, &host, &mut raster).unwrap();
        let expected = ((256 * w + 256) * 4) as usize;
        assert_eq!(&raster.pixels[expected..expected + 4], &full[expected..expected + 4], "global source x301 must remain gray instead of tile fallback x354 black");
        assert_eq!(tools.repair.export_state_json(), before, "job-local source resolution must preserve accepted tools");
        assert_eq!(host.used_bytes(), 0);
    }

    #[test]
    fn spot_auto_heal_removes_dark_blemish_on_gradient() {
        let (w, h) = (160u32, 160u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let g = (110 + (x * 80) / w) as u8;
                let off = ((y * w + x) * 4) as usize;
                img[off..off + 4].copy_from_slice(&[g, g, g, 255]);
            }
        }
        // Paint a dark spot at center (80, 80) radius 5
        for y in 75..=85 {
            for x in 75..=85 {
                if ((x as i32 - 80).pow(2) + (y as i32 - 80).pow(2)) <= 25 {
                    let off = ((y * w + x) * 4) as usize;
                    img[off..off + 4].copy_from_slice(&[20, 20, 20, 255]);
                }
            }
        }
        let mut st = RepairState::default();
        assert!(st.push_stroke(
            RepairStroke {
                mode: RepairMode::Spot,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[0.5, 0.5]],
                radius: 0.055,
                feather: 0.4,
                opacity: 1.0,
                source_offset: None,
            },
            Some((&img, w, h)),
        ));
        let mut out = img.clone();
        st.apply_full(&mut out, w, h);
        let center_luma = out[((80 * w + 80) * 4) as usize];
        assert!(
            (center_luma as i32 - 150).abs() < 12,
            "expected seamless gradient heal near ~150, got {center_luma}"
        );
    }

    #[test]
    fn clone_stamp_copies_source_and_supports_blend_modes_and_undo() {
        let (w, h) = (128u32, 128u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let col = if x < 64 { [220, 40, 40, 255] } else { [40, 40, 220, 255] };
                img[off..off + 4].copy_from_slice(&col);
            }
        }
        let mut st = RepairState::default();
        st.push_stroke(
            RepairStroke {
                mode: RepairMode::Stamp,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[0.75, 0.5]],
                radius: 0.1,
                feather: 0.2,
                opacity: 1.0,
                source_offset: Some([-0.5, 0.0]),
            },
            None,
        );
        let mut out = img.clone();
        st.apply_full(&mut out, w, h);
        let off = ((64 * w + 96) * 4) as usize;
        assert!(out[off] > 200 && out[off + 2] < 60, "clone stamp must copy red onto blue");

        assert!(st.undo());
        assert!(!st.is_active());
        assert!(st.redo());
        let exported = st.export_state_json().expect("non-empty repair export");
        let mut restored = RepairState::default();
        restored
            .import_state_json(Some(&exported))
            .expect("import repair state");
        assert_eq!(restored.count(), 1);
        let mut out2 = img.clone();
        restored.apply_full(&mut out2, w, h);
        assert_eq!(out, out2, "repair export/import round-trip must be bit-identical");

        assert!(st.clear());
        assert!(!st.is_active());
    }

    #[test]
    fn ai_patches_persist_losslessly_in_v2_roundtrip() {
        let mut st = RepairState::default();
        st.push_stroke(
            RepairStroke {
                mode: RepairMode::Spot,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[0.2, 0.2]],
                radius: 0.05,
                feather: 0.3,
                opacity: 0.9,
                source_offset: Some([0.1, 0.0]),
            },
            None,
        );
        let patch_rgba = vec![120u8, 180, 90, 255, 40, 60, 200, 128, 10, 20, 30, 0, 250, 240, 230, 255];
        st.push_ai_patches(vec![AiInpaintPatch {
            rect_norm: [0.25, 0.25, 0.5, 0.5],
            width: 2,
            height: 2,
            rgba: patch_rgba.clone(),
            base_alpha: None,
            cached_png_b64: None,
            cached_base_alpha_b64: None,
            source_crop: None,
        }]);
        let exported = st.export_state_json().expect("v2 export");
        assert!(exported.contains("\"version\":2"));
        let mut restored = RepairState::default();
        restored
            .import_state_json(Some(&exported))
            .expect("v2 import");
        assert_eq!(restored.count(), 2);
        let mut canvas_a = vec![100u8; 32 * 32 * 4];
        let mut canvas_b = canvas_a.clone();
        st.apply_full(&mut canvas_a, 32, 32);
        restored.apply_full(&mut canvas_b, 32, 32);
        assert_eq!(canvas_a, canvas_b, "v2 AI patch + stroke roundtrip must be bit-identical");
    }

    #[test]
    fn region_cross_boundary_clone_matches_full_frame_bit_for_bit() {
        let (w, h) = (160u32, 160u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                img[off..off + 4].copy_from_slice(&[
                    ((x * 3) % 255) as u8,
                    ((y * 5) % 255) as u8,
                    (((x + y) * 2) % 255) as u8,
                    255,
                ]);
            }
        }
        // Clone from x=0.18 (left tile) into x=0.68 (right tile) — source is completely outside [80..160]!
        let mut st = RepairState::default();
        st.push_stroke(
            RepairStroke {
                mode: RepairMode::Stamp,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[0.68, 0.5]],
                radius: 0.08,
                feather: 0.3,
                opacity: 1.0,
                source_offset: Some([-0.5, 0.0]),
            },
            None,
        );
        let mut full_out = img.clone();
        st.apply_full(&mut full_out, w, h);

        // Render right-half region [80..160, 0..160] using asymmetric padding_for_region
        let (ox, oy, rw, rh) = (80u32, 0u32, 80u32, 160u32);
        let (pl, pt, pr, pb) = st.padding_for_region(ox, oy, rw, rh, w, h);
        assert!(pl >= 60, "expected left padding to reach source across tile boundary, got {pl}");
        let fx0 = ox.saturating_sub(pl);
        let fy0 = oy.saturating_sub(pt);
        let fx1 = (ox + rw + pr).min(w);
        let fy1 = (oy + rh + pb).min(h);
        let fw = fx1 - fx0;
        let fh = fy1 - fy0;
        let mut region_buf = vec![0u8; (fw * fh * 4) as usize];
        for row in 0..fh {
            let s0 = (((fy0 + row) * w + fx0) * 4) as usize;
            let d0 = (row * fw * 4) as usize;
            region_buf[d0..d0 + (fw * 4) as usize]
                .copy_from_slice(&img[s0..s0 + (fw * 4) as usize]);
        }
        st.apply_region(&mut region_buf, fw, fh, fx0, fy0, w, h);
        let dx0 = ox - fx0;
        let dy0 = oy - fy0;
        for row in 0..rh {
            let tile_s = (((dy0 + row) * fw + dx0) * 4) as usize;
            let full_s = (((oy + row) * w + ox) * 4) as usize;
            assert_eq!(
                &region_buf[tile_s..tile_s + (rw * 4) as usize],
                &full_out[full_s..full_s + (rw * 4) as usize],
                "cross-boundary clone tile row {row} must match full frame bit-for-bit"
            );
        }
    }

    #[test]
    fn poisson_patch_heal_matches_steep_lighting_gradient_without_halo() {
        let (w, h) = (160u32, 160u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        // Steep gradient: 60 on left -> 220 on right, plus subtle fine grain
        for y in 0..h {
            for x in 0..w {
                let base = 60.0 + (x as f32 / w as f32) * 160.0;
                let grain = if (x + y) % 2 == 0 { 2.0 } else { -2.0 };
                let g = (base + grain).clamp(0.0, 255.0).round() as u8;
                let off = ((y * w + x) * 4) as usize;
                img[off..off + 4].copy_from_slice(&[g, g, g, 255]);
            }
        }
        // Dark blemish at (100, 80) where true gradient is ~160
        for y in 72..=88 {
            for x in 92..=108 {
                if ((x as i32 - 100).pow(2) + (y as i32 - 80).pow(2)) <= 64 {
                    let off = ((y * w + x) * 4) as usize;
                    img[off..off + 4].copy_from_slice(&[25, 25, 25, 255]);
                }
            }
        }
        // Explicitly patch from much darker region 60px to the left (true luma ~100, diff = +60!)
        let mut st = RepairState::default();
        st.push_stroke(
            RepairStroke {
                mode: RepairMode::Patch,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[100.0 / 160.0, 80.0 / 160.0]],
                radius: 0.08,
                feather: 0.25,
                opacity: 1.0,
                source_offset: Some([-60.0 / 160.0, 0.0]),
            },
            None,
        );
        let mut out = img.clone();
        st.apply_full(&mut out, w, h);
        let center_luma = out[((80 * w + 100) * 4) as usize] as i32;
        assert!(
            (center_luma - 160).abs() <= 6,
            "Poisson seamless healing across +60 luminance shift must match ~160 tightly, got {center_luma}"
        );
    }

    #[test]
    fn large_brush_multigrid_and_mean_normalized_auto_source_heal_smoothly() {
        let (w, h) = (320u32, 320u32);
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let luma = (50.0 + (x as f32 / w as f32) * 140.0).round() as u8;
                let off = ((y * w + x) * 4) as usize;
                img[off..off + 4].copy_from_slice(&[luma, luma, luma, 255]);
            }
        }
        // Large radius 45px brush healing a 28px defect at (192, 160) (`rw = 144 >= 128px` V-cycle Multigrid)
        for y in 132..=188 {
            for x in 164..=220 {
                if ((x as i32 - 192).pow(2) + (y as i32 - 160).pow(2)) <= 28 * 28 {
                    let off = ((y * w + x) * 4) as usize;
                    img[off..off + 4].copy_from_slice(&[20, 20, 20, 255]);
                }
            }
        }
        let mut st = RepairState::default();
        assert!(st.push_stroke(
            RepairStroke {
                mode: RepairMode::Spot,
                blend_mode: CloneBlendMode::Normal,
                points: vec![[192.0 / 320.0, 160.0 / 320.0]],
                radius: 45.0 / 320.0,
                feather: 0.3,
                opacity: 1.0,
                source_offset: None,
            },
            Some((&img, w, h)),
        ));
        let mut out = img.clone();
        st.apply_full(&mut out, w, h);
        let center_luma = out[((160 * w + 192) * 4) as usize] as i32;
        let expected = (50.0_f32 + (192.0_f32 / 320.0_f32) * 140.0_f32).round() as i32;
        assert!(
            (center_luma - expected).abs() <= 14,
            "large-brush Multigrid heal expected ~{expected}, got {center_luma}"
        );
    }
