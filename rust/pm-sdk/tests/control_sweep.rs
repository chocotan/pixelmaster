//! Local exploratory scan. A response alone is never a visual acceptance verdict.
use anyhow::{ensure, Result};
use pm_sdk::{Backend, PreviewOptions, Recipe, SdkConfig, Session};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

// Fixed positive anchors on the 1200px display, independent of the current parser.
// A changed pixel elsewhere cannot rescue a dead control.
const ANCHORS: &[(&str, &str, [u32; 4])] = &[
    ("DSC04494", "retouchBlemish", [300, 250, 430, 400]),
    ("DSC04494", "retouchLipWrinkles", [340, 335, 400, 380]),
    ("DSC07526", "retouchNasolabialFolds", [340, 390, 440, 470]),
    ("DSC07526", "teethWhite", [340, 430, 430, 485]),
    ("DSC06729", "retouchCheekWrinkles", [315, 490, 435, 595]),
    ("DSC06729", "retouchGlassesGlare", [290, 390, 550, 530]),
    ("DSC08394", "longLegs", [175, 710, 635, 1070]),
];

#[test]
#[ignore = "requires the desktop inventory, private portraits and production model folder"]
fn single_control_responses() -> Result<()> {
    let root = PathBuf::from(std::env::var("PM_RETOUCH_TEST_OUTPUT")?);
    fs::create_dir_all(&root)?;
    let controls: Vec<Value> =
        serde_json::from_slice(&fs::read(std::env::var("PM_QA_CONTROL_LIST")?)?)?;
    let mut config = SdkConfig::from_environment()?;
    config.backend = Backend::Cpu;

    let input = PathBuf::from(std::env::var("PM_RETOUCH_TEST_IMAGE")?);
    let folder = input.parent().unwrap();
    let mut unresolved = std::collections::BTreeSet::new();
    let mut errors = 0;
    let mut exercised = std::collections::BTreeSet::new();
    for (idx, path) in [
        input.clone(),
        folder.join("DSC07526.jpg"),
        folder.join("DSC08394.jpg"),
        folder.join("DSC06729.jpg"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut session = Session::new(config.clone())?;
        let sample = path.file_stem().unwrap().to_str().unwrap();
        let root = root.join(sample);
        fs::create_dir_all(&root)?;
        session.open(&path)?;
        session.analyze(false)?;
        let options = PreviewOptions {
            max_width: 1200,
            max_height: 1200,
            neutral_compare: false,
        };
        let off = session.render_preview(&Recipe::default(), options)?;
        let mut rows = Vec::new();
        let mut wrinkles = BTreeMap::new();
        for c in &controls {
            // Switches, paired fields and modifiers need a recipe with explicit dependencies.
            if c["disabled"].is_string() || c["recipe"].is_null() || !c["parent"].is_null() || c["modifier"] == true {
                continue;
            }
            let field = c["recipe"].as_str().unwrap();
            for value in [&c["min"], &c["max"]] {
                if *value == c["default"] {
                    continue;
                }
                let id = (field, value.to_string());
                let wrinkle = c["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|m| m == "face_wrinkles");
                let anchor = ANCHORS
                    .iter()
                    .find(|&&(name, key, _)| name == sample && key == field && *value == c["max"]);
                if idx > 0 && !unresolved.contains(&id) && !wrinkle && anchor.is_none() {
                    continue;
                }
                let mut row = json!({"field":field, "label":c["label"], "section":c["section"], "value":value});
                let t = Instant::now();
                let result = (|| -> Result<()> {
                    let recipe: Recipe =
                        serde_json::from_value(json!({"version":2,"params":{(field):value}}))?;
                    recipe.validate()?;
                    ensure!(
                        serde_json::to_value(&recipe.params)?[field] == *value,
                        "lost recipe value"
                    );
                    let on = session.render_preview(&recipe, options)?;
                    ensure!(
                        (off.width, off.height) == (on.width, on.height),
                        "unexpected geometry"
                    );
                    let mut changed = 0;
                    let mut in_zone = 0;
                    let mut brightness = 0i64;
                    let mut peak = 0;
                    let mut bounds = [on.width, on.height, 0, 0];
                    let mut delta = Vec::new();
                    for (i, (a, b)) in on
                        .rgba
                        .chunks_exact(4)
                        .zip(off.rgba.chunks_exact(4))
                        .enumerate()
                    {
                        let d = (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap();
                        if wrinkle {
                            delta.push(d);
                        }
                        peak = peak.max(d);
                        if d >= 3 {
                            changed += 1;
                            let x = i as u32 % on.width;
                            let y = i as u32 / on.width;
                            if let Some(&(_, _, [l, t, r, btm])) = anchor {
                                if (l..r).contains(&x) && (t..btm).contains(&y) {
                                    in_zone += 1;
                                    brightness +=
                                        (0..3).map(|k| a[k] as i64 - b[k] as i64).sum::<i64>();
                                }
                            }
                            bounds = [
                                x.min(bounds[0]),
                                y.min(bounds[1]),
                                (x + 1).max(bounds[2]),
                                (y + 1).max(bounds[3]),
                            ];
                        }
                    }
                    if wrinkle {
                        wrinkles.insert(field.to_owned(), delta);
                    }
                    if changed >= 20 {
                        unresolved.remove(&id);
                    } else if idx == 0 {
                        unresolved.insert(id);
                    }
                    // Preserve fixed off/on/difference tiles even for completely dead controls.
                    if wrinkle || changed < 20 || anchor.is_some() {
                        let mut board = image::RgbImage::new(on.width * 3, on.height);
                        for (i, (a, b)) in on
                            .rgba
                            .chunks_exact(4)
                            .zip(off.rgba.chunks_exact(4))
                            .enumerate()
                        {
                            let x = i as u32 % on.width;
                            let y = i as u32 / on.width;
                            board.put_pixel(x, y, image::Rgb([b[0], b[1], b[2]]));
                            board.put_pixel(x + on.width, y, image::Rgb([a[0], a[1], a[2]]));
                            board.put_pixel(
                                x + 2 * on.width,
                                y,
                                image::Rgb(
                                    [0, 1, 2].map(|k| a[k].abs_diff(b[k]).saturating_mul(8)),
                                ),
                            );
                        }
                        let file = format!("{field}-{value}-x8.jpg");
                        board.save(root.join(&file))?;
                        row["board"] = json!(file);
                    }
                    row["peak"] = json!(peak);
                    row["changed"] = json!(changed);
                    row["response"] = json!(if peak == 0 {
                        "zero"
                    } else if changed < 20 {
                        "weak"
                    } else {
                        "visible"
                    });
                    if changed > 0 {
                        row["box"] = json!(bounds);
                    }
                    if let Some(&(_, key, zone)) = anchor {
                        exercised.insert(key);
                        row["zone"] = json!(zone);
                        row["in_zone"] = json!(in_zone);
                        row["signed_rgb"] = json!(brightness);
                        ensure!(
                            in_zone >= 20,
                            "insufficient response in annotated target region"
                        );
                        if key == "teethWhite" {
                            ensure!(brightness > 0, "teeth whitening darkened the tooth region");
                        }
                    }
                    Ok(())
                })();
                if let Err(err) = result {
                    row["error"] = json!(format!("{err:#}"));
                    errors += 1;
                }
                row["ms"] = json!(t.elapsed().as_millis());
                eprintln!("{row}");
                rows.push(row);
            }
        }
        // Directional overlap of |delta|. Empty denominators are unmeasured, not zero overlap.
        let mut overlap = Vec::new();
        for (b, right) in &wrinkles {
            let mag: u64 = right.iter().map(|v| *v as u64).sum();
            for (a, left) in &wrinkles {
                if a != b {
                    let shared: u64 = left.iter().zip(right).map(|(x, y)| *x.min(y) as u64).sum();
                    overlap.push(
                    json!({"a":a,"b":b,"fraction_of_b":(mag>0).then(||shared as f64/mag as f64)}),
                );
                }
            }
        }
        fs::write(
            root.join("responses.json"),
            serde_json::to_vec_pretty(&json!({
                "rows":rows, "wrinkle_overlap":overlap, "width":off.width, "height":off.height,
                "input":path.file_name().unwrap().to_string_lossy()
            }))?,
        )?;
        ensure!(
            !rows.is_empty() && wrinkles.len() == 8,
            "incomplete independent control set"
        );
    }
    ensure!(exercised.len() == ANCHORS.len(), "missing positive anchor");
    ensure!(errors == 0, "{errors} SDK errors; inspect responses.json");
    Ok(())
}
