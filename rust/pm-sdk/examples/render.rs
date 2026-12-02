//! cargo run --release -p pm-sdk --example render -- SDK_CONFIG INPUT RECIPE OUTPUT.jpg
use anyhow::{Context,Result};
use pm_sdk::{ExportOptions,Recipe,SdkConfig,Session};
use std::path::PathBuf;
fn main()->Result<()> {
    let args:Vec<_>=std::env::args().skip(1).collect();
    anyhow::ensure!(args.len()==4,"Usage: render SDK_CONFIG INPUT RECIPE OUTPUT.jpg");
    let mut session=Session::new(SdkConfig::from_file(&args[0])?)?;
    session.open(&args[1])?;
    if session.config().models_dir.is_some() {session.analyze(false)?;}
    let recipe=Recipe::from_file(&args[2])?;
    let path=PathBuf::from(&args[3]);
    let format=path.extension().and_then(|s|s.to_str()).context("output extension required")?.to_string();
    let result=session.export(&recipe,ExportOptions{path,format,quality:95})?;
    println!("{}",serde_json::to_string_pretty(&result)?);
    session.close();Ok(())
}
