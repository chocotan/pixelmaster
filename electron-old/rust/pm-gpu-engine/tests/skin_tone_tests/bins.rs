//! Exhaustive source-domain checks for native Halide's adaptive integer binning.
use super::super::*;
use std::{io::Write, process::Stdio};

pub fn verify(directory: &std::path::Path) -> usize {
    let mut requests = String::new();
    for degree in 0..=100 {
        for mean in 0..=255 {
            requests.push_str(&format!("{degree} {mean}\n"));
        }
    }
    for half in 0..=200 {
        for mean in [
            1.00001, 129.999, 130.001, 139.999, 140.001, 159.999, 160.001, 179.999, 180.001,
            199.999, 200.001,
        ] {
            requests.push_str(&format!("{} {mean}\n", half as f32 * 0.5));
        }
    }
    let mut seed = 0x5bd1_e995u32;
    for _ in 0..32768 {
        let values = [100.0, 255.0].map(|scale| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            ((seed >> 8) as f32 / 16_777_215.0) * scale
        });
        requests.push_str(&format!("{} {}\n", values[0], values[1]));
    }
    let mut child = Command::new(directory.join("probe_skin_tone_bins"))
        .arg(directory)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(requests.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::write(
        directory.join("native-translucency-bins.txt"),
        &output.stdout,
    )
    .unwrap();
    assert!(Command::new("python3")
        .arg(root().join("ml/tools/explain_skin_tone_lowering.py"))
        .status()
        .unwrap()
        .success());
    let text = String::from_utf8(output.stdout).unwrap();
    let mut failures = Vec::new();
    let mut count = 0;
    for line in text.lines() {
        let row: Vec<f32> = line
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(row.len(), 8);
        let actual = skin::translucency(row[0], row[1]);
        let expected = (row[2] as usize, row[3] as usize, [row[4], row[5], row[6]]);
        if actual != expected {
            if failures.len() < 12 {
                eprintln!(
                    "degree={} mean={} Rust={actual:?} native={expected:?}",
                    row[0], row[1]
                );
            }
            failures.push(format!("{} {} {:?} {:?}", row[0], row[1], actual, expected));
        }
        count += 1;
    }
    std::fs::write(directory.join("bin-failures.txt"), failures.join("\n")).unwrap();
    println!(
        "Native translucency bins: {count} checked, {} mismatches",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "native translucency binning differs in {} cases",
        failures.len()
    );
    count
}
