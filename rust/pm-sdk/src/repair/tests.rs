use super::*;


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
