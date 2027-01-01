//! Prevent the explicit ownership table from drifting away from the real SDK producer.
#[test]
fn sdk_liquify_fields_have_explicit_sidecar_ownership() {
    let sdk = include_str!("../../../pm-sdk/src/masks/warp.rs");
    let body = sdk
        .split("fn liquify_params_from_adjust(")
        .nth(1)
        .unwrap()
        .split("\n}")
        .next()
        .unwrap();
    let mut expected = std::collections::BTreeSet::new();
    for line in body.lines() {
        let Some((_, name)) = line.split_once(": params.") else {
            continue;
        };
        let name = name.trim_end_matches(',');
        if matches!(name, "body_height" | "long_legs") {
            continue;
        }
        let mut parts = name.split('_');
        let mut camel = parts.next().unwrap().to_owned();
        for part in parts {
            let mut chars = part.chars();
            camel.extend(chars.next().unwrap().to_uppercase());
            camel.extend(chars);
        }
        expected.insert(camel);
    }
    expected.insert("activeFace".into());
    let actual: std::collections::BTreeSet<_> = super::geometry::FIELDS
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(
        actual, expected,
        "regenerate ml/tools/generate_wgpu_geometry_fields.py after SDK changes"
    );
    for field in actual {
        assert_eq!(
            super::disposition(&field),
            Some(if field == "activeFace" {
                super::Disposition::Supported
            } else {
                super::Disposition::SidecarDriven
            }),
            "{field}"
        );
    }
    assert_eq!(
        super::disposition("skinSmooth"),
        Some(super::Disposition::Supported),
        "verified S3 mapping must stay supported"
    );
    assert_eq!(
        super::disposition("eyelightAmount"),
        Some(super::Disposition::Supported),
        "S6 maps the active eye-light preset and amount"
    );
    for field in [
        "retouchDoubleChin",
        "retouchTeethRepair",
        "retouchTexturedSmooth",
    ] {
        assert_eq!(
            super::disposition(field),
            Some(super::Disposition::DeferredPhase2or3),
            "unmigrated AI or unmapped SDK field must remain rejected: {field}"
        );
    }
}
