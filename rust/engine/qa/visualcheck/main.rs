pub mod visual_regression;

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;
use visual_regression::{
    approve_visual_run, compare_visual_run, load_visual_suite, ApproveOptions,
};

#[derive(Debug)]
struct Arguments {
    mode: String,
    values: BTreeMap<String, String>,
    replace: bool,
    rebind: bool,
}

fn parse_arguments() -> Result<Arguments> {
    let mut arguments = std::env::args().skip(1);
    let mode = arguments
        .next()
        .context("usage: visualcheck <compare|approve> [options]")?;
    if mode != "compare" && mode != "approve" {
        bail!("visualcheck mode must be compare or approve");
    }
    let mut values = BTreeMap::new();
    let mut replace = false;
    let mut rebind = false;
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--replace" => replace = true,
            "--rebind" => rebind = true,
            "--manifest" | "--actual-dir" | "--baseline-dir" | "--report-dir" | "--backend"
            | "--suite" | "--reason" => {
                let value = arguments
                    .next()
                    .with_context(|| format!("{argument} requires a value"))?;
                if values.insert(argument, value).is_some() {
                    bail!("duplicate visualcheck option");
                }
            }
            _ => bail!("unknown visualcheck option: {argument}"),
        }
    }
    if mode == "compare" && (replace || rebind || values.contains_key("--reason")) {
        bail!("approval-only options are invalid in compare mode");
    }
    if rebind && !replace {
        bail!("--rebind requires --replace");
    }
    Ok(Arguments {
        mode,
        values,
        replace,
        rebind,
    })
}

fn required_path(values: &BTreeMap<String, String>, name: &str) -> Result<PathBuf> {
    values
        .get(name)
        .map(PathBuf::from)
        .with_context(|| format!("missing required option {name}"))
}

fn required_string<'a>(values: &'a BTreeMap<String, String>, name: &str) -> Result<&'a str> {
    values
        .get(name)
        .map(String::as_str)
        .with_context(|| format!("missing required option {name}"))
}

fn main() -> Result<()> {
    let arguments = parse_arguments()?;
    let manifest = required_path(&arguments.values, "--manifest")?;
    let actual_dir = required_path(&arguments.values, "--actual-dir")?;
    let baseline_dir = required_path(&arguments.values, "--baseline-dir")?;
    let report_dir = required_path(&arguments.values, "--report-dir")?;
    let backend = required_string(&arguments.values, "--backend")?;
    let expected_suite = required_string(&arguments.values, "--suite")?;
    let loaded = load_visual_suite(&manifest)?;
    if loaded.suite.suite != expected_suite {
        bail!(
            "visual manifest suite {} does not match requested suite {}",
            loaded.suite.suite,
            expected_suite
        );
    }
    let report = if arguments.mode == "compare" {
        compare_visual_run(&manifest, &actual_dir, &baseline_dir, &report_dir, backend)
            .with_context(|| format!("visual regression report_dir={}", report_dir.display()))?
    } else {
        let reason = required_string(&arguments.values, "--reason")?;
        approve_visual_run(ApproveOptions {
            suite_path: &manifest,
            actual_dir: &actual_dir,
            baseline_dir: &baseline_dir,
            report_dir: &report_dir,
            backend,
            reason,
            replace: arguments.replace,
            rebind: arguments.rebind,
        })
        .with_context(|| format!("visual regression report_dir={}", report_dir.display()))?
    };
    println!(
        "VISUAL_CHECK_PASS suite={} backend={} golden={} assertions={} authority_drift={}",
        report.suite,
        report.backend,
        report.golden.len(),
        report.assertions.len(),
        report.authority_drift.len()
    );
    Ok(())
}
