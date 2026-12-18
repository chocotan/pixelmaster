use super::*;
    use crate::decode::{ExifInfo, SourceEncoding};

    fn make_synthetic_dcp(little: bool) -> Vec<u8> {
        let u16b = |v: u16| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let u32b = |v: u32| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let srat = |v: f64| {
            let n = (v * 10000.0).round() as i32;
            let d = 10000i32;
            let mut b = if little { n.to_le_bytes().to_vec() } else { n.to_be_bytes().to_vec() };
            b.extend(if little { d.to_le_bytes() } else { d.to_be_bytes() });
            b
        };
        let f32b = |v: f32| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let ascii = |s: &str| {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            b
        };

        let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
            (TAG_UNIQUE_CAMERA_MODEL, 2, 14, ascii("SONY ILCE-7M4")),
            (TAG_COLOR_MATRIX_1, 10, 9, [0.9, -0.3, -0.05, -0.4, 1.2, 0.2, -0.05, 0.15, 0.7].iter().flat_map(|v| srat(*v)).collect()),
            (TAG_CALIBRATION_ILLUMINANT_1, 3, 1, [u16b(21), vec![0, 0]].concat()),
            (TAG_PROFILE_NAME, 2, 16, ascii("Camera Standard")),
            (TAG_PROFILE_HUE_SAT_MAP_DIMS, 4, 3, [u32b(2), u32b(2), u32b(1)].concat()),
            (
                TAG_PROFILE_HUE_SAT_MAP_DATA_1,
                11,
                12,
                [0.0f32, 1.0, 1.0, 4.0, 1.12, 1.0, 0.0, 1.0, 1.0, -4.0, 0.92, 1.0]
                    .iter()
                    .flat_map(|v| f32b(*v))
                    .collect(),
            ),
            (
                TAG_PROFILE_TONE_CURVE,
                11,
                6,
                [0.0f32, 0.0, 0.5, 0.55, 1.0, 1.0].iter().flat_map(|v| f32b(*v)).collect(),
            ),
        ];
        entries.sort_by_key(|e| e.0);

        let mut out = if little { b"IIRC".to_vec() } else { b"MMCR".to_vec() };
        out.extend(u32b(8));
        let n = entries.len();
        let mut data_off = 8 + 2 + n * 12 + 4;
        let mut ifd = u16b(n as u16);
        let mut tail = Vec::new();
        for (tag, ty, count, payload) in &entries {
            ifd.extend(u16b(*tag));
            ifd.extend(u16b(*ty));
            ifd.extend(u32b(*count));
            if payload.len() <= 4 {
                let mut p = payload.clone();
                p.resize(4, 0);
                ifd.extend(p);
            } else {
                ifd.extend(u32b(data_off as u32));
                tail.extend(payload);
                data_off += payload.len();
                if data_off % 2 == 1 {
                    tail.push(0);
                    data_off += 1;
                }
            }
        }
        ifd.extend(u32b(0));
        out.extend(ifd);
        out.extend(tail);
        out
    }

    #[test]
    fn parses_little_and_big_endian_dcp_and_matches_camera_models() {
        for le in [true, false] {
            let bytes = make_synthetic_dcp(le);
            assert!(is_dcp(&bytes));
            let prof = parse_dcp(&bytes).unwrap();
            assert_eq!(prof.name, "Camera Standard");
            assert_eq!(prof.camera_model, "SONY ILCE-7M4");
            assert!(prof.color_matrix[0].is_some());
            assert!(prof.hue_sat_map[0].is_some());
            assert!(prof.tone_curve.is_some());
            assert!(camera_model_matches(&prof.camera_model, "SONY", "ILCE-7M4"));
            assert!(camera_model_matches(&prof.camera_model, "Sony", "ILCE-7M4"));
            assert!(camera_model_matches(&prof.camera_model, "", "ILCE-7M4"));
            assert!(!camera_model_matches(&prof.camera_model, "SONY", "ILCE-7"));
            assert!(!camera_model_matches(&prof.camera_model, "SONY", "ILCE-7CM2"));
        }
    }

    #[test]
    fn neutral_gray_remains_neutral_through_dcp_pipeline() {
        let prof = parse_dcp(&make_synthetic_dcp(true)).unwrap();
        let mut pixels = Vec::with_capacity(8);
        for v in [0.5f32, 0.5, 0.5, 1.0] {
            pixels.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        let img = DecodedImage {
            width: 1,
            height: 1,
            pixels_f16: pixels,
            encoding: SourceEncoding::LinearSrgb,
            as_shot_wb: Some(crate::raw::AsShotWb { kelvin: 6500.0, tint: 0.0 }),
            format: "RAW".into(),
            exif: ExifInfo::default(),
            optical: None,
        };
        let meta = RawColorMeta {
            make: "SONY".into(),
            model: "ILCE-7M4".into(),
            rgb_cam: [
                [1.4, -0.3, -0.1],
                [-0.2, 1.3, -0.1],
                [0.0, -0.2, 1.2],
            ],
        };
        let out = prof.apply_to_decoded(&img, Some(&meta), 100.0);
        let r = half::f16::from_le_bytes([out.pixels_f16[0], out.pixels_f16[1]]).to_f32();
        let g = half::f16::from_le_bytes([out.pixels_f16[2], out.pixels_f16[3]]).to_f32();
        let b = half::f16::from_le_bytes([out.pixels_f16[4], out.pixels_f16[5]]).to_f32();
        assert!((r - g).abs() < 0.005 && (g - b).abs() < 0.005, "neutral gray drifted: {r} {g} {b}");
        assert!(r > 0.52 && r < 0.58, "expected tone curve lift at 0.5 -> ~0.55, got {r}");
    }

    #[test]
    #[ignore = "requires PM_DCP_TEST_PROFILE external camera profile"]
    fn parses_external_rawtherapee_sony_dcp() {
        let path = std::env::var_os("PM_DCP_TEST_PROFILE").expect("set PM_DCP_TEST_PROFILE");
        let prof = load_dcp(Path::new(&path)).unwrap();
        assert!(camera_model_matches(&prof.camera_model, "SONY", "ILCE-7M4"));
        assert!(prof.color_matrix[0].is_some());
    }
