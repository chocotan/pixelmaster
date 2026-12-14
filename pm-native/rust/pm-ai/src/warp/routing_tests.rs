//! CPU-only regressions for shared typed reshape routing.
use super::*;

#[test]
#[ignore = "requires an existing public QA analysis cache; CPU only, no models"]
fn cached_body_routing_diagnostics() {
    use std::io::Read;
    let cache = std::path::PathBuf::from(std::env::var_os("PM_GEOMETRY_QA_CACHE").unwrap());
    let mut file = std::fs::File::open(&cache).unwrap();
    let read = |file: &mut std::fs::File, n: usize| {
        let mut bytes = vec![0; n];
        file.read_exact(&mut bytes).unwrap();
        bytes
    };
    assert_eq!(read(&mut file, 8), b"PMAIC11\0");
    let n = u32::from_le_bytes(read(&mut file, 4).try_into().unwrap()) as usize;
    read(&mut file, n);
    let n = u64::from_le_bytes(read(&mut file, 8).try_into().unwrap()) as usize;
    let photo = String::from_utf8(read(&mut file, n)).unwrap();
    assert!(photo.contains("/source-copy/"));
    assert!([
        "/body_standing_crhd_0e86.jpg",
        "/body_standing_atr_8506.jpg",
        "/neck_chest_cihp_0022361.jpg"
    ]
    .iter()
    .any(|name| photo.ends_with(name)));
    read(&mut file, 16);
    let photo_digest = read(&mut file, 32).try_into().unwrap();
    let models_digest = read(&mut file, 32).try_into().unwrap();
    let key = crate::analysis_cache::AnalysisCacheKey::from_digests(
        std::path::Path::new(&photo),
        photo_digest,
        models_digest,
    )
    .unwrap();
    let a = crate::analysis_cache::read_in(&key, cache.parent().unwrap()).unwrap();
    eprintln!(
        "source={photo}, canvas={}x{}, faces={}, poses={:?}, bankBytes={:?}",
        a.source_width,
        a.source_height,
        a.context.faces.len(),
        a.context.poses,
        a.local_tone_bank.as_ref().map(Vec::len)
    );
    type Setter = fn(&mut LiquifyParams, f32);
    let controls: [(&str, Setter); 16] = [
        ("bodyFluency", |p, v| p.body_fluency = v),
        ("upperBodyLen", |p, v| p.upper_body_len = v),
        ("waistLen", |p, v| p.waist_len = v),
        ("littleHead", |p, v| p.little_head = v),
        ("neckLen", |p, v| p.neck_len = v),
        ("slimNeck", |p, v| p.slim_neck = v),
        ("swanNeck", |p, v| p.swan_neck = v),
        ("rightShoulder", |p, v| p.right_shoulder = v),
        ("shoulderWidth", |p, v| p.shoulder_width = v),
        ("chestEnlarge", |p, v| p.chest_enlarge = v),
        ("chestLift", |p, v| p.chest_lift = v),
        ("slimWaist", |p, v| p.slim_waist = v),
        ("hips", |p, v| p.hips = v),
        ("thigh", |p, v| p.thigh = v),
        ("slimArm", |p, v| p.slim_arm = v),
        ("calf", |p, v| p.calf = v),
    ];
    for selected in std::iter::once(None).chain((0..a.context.faces.len()).map(Some)) {
        for (name, set) in controls {
            for raw in [-100.0, -50.0, 0.0, 50.0, 100.0] {
                let mut p = LiquifyParams::default();
                set(&mut p, raw);
                let local = body_shaping_controls::build_local_controls(&a, &p, selected);
                let zones: Vec<_> = local
                    .zones
                    .iter()
                    .filter(|z| z.feature_key.as_str() == name)
                    .map(|z| (z.owner, z.intensity, z.points.len(), z.guards.len()))
                    .collect();
                let program = PreparedBodyProgram::prepare(&a, &p, selected).unwrap();
                let support = program.report.feature(name).unwrap();
                assert_eq!(support.raw_value, raw);
                eprintln!("control={name} selected={selected:?} raw={raw} zones={zones:?} support={support:?}");
                if raw == 0.0 {
                    assert!(program.is_identity());
                }
            }
        }
    }
    if photo.ends_with("/body_standing_crhd_0e86.jpg") {
        for (name, set) in controls
            .into_iter()
            .filter(|(name, _)| ["thigh", "slimArm"].contains(name))
        {
            let strengths: &[f32] = if name == "slimArm" {
                &[-100.0, -50.0, 0.0, 50.0, 100.0, 0.0]
            } else {
                &[0.0, 50.0, 100.0, 0.0]
            };
            let mut maps = Vec::new();
            for &raw in strengths {
                let mut p = LiquifyParams::default();
                set(&mut p, raw);
                let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
                if raw != 0.0 {
                    assert!(program.report.feature(name).unwrap().applied);
                }
                let mut map = Vec::new();
                for y in 0..64 {
                    for x in 0..64 {
                        let point = [
                            (x as f32 + 0.5) * a.source_width as f32 / 64.0 - 0.5,
                            (y as f32 + 0.5) * a.source_height as f32 / 64.0 - 0.5,
                        ];
                        let source = program.inverse_pixel_center(point).unwrap();
                        assert!(source.iter().all(|v| v.is_finite()));
                        if raw == 0.0 {
                            assert_eq!(source, point);
                        }
                        map.push(source);
                    }
                }
                maps.push(map);
            }
            let n = maps.len();
            assert_ne!(
                maps[n - 3],
                maps[n - 2],
                "{name} positive half/full backmaps collapsed"
            );
            assert_eq!(
                maps[n - 4],
                maps[n - 1],
                "{name} exact neutral reset changed"
            );
            if name == "slimArm" {
                assert_ne!(maps[0], maps[1], "negative half/full backmaps collapsed");
            }
            eprintln!("VERIFIED {name}: 4096 source-coordinate queries per strength; signed half/full distinct, exact neutral reset");
        }
    }
}
