//! Manual Liquify command bridge, automatic semantic freeze projection,
//! comparison viewport rendering, and manual-tool history restore adapters.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use pm_engine::crop::CropSettings;

use crate::types::{AdjustParams, OverlayFrame, Recipe};
use crate::{liquify, masks, Session, ViewportJob, ViewportResult};

const FREEZE_PROJECTION_MAX_EDGE: u32 = 512;
const FREEZE_ALPHA_MIN_ACTIVE: u8 = 1;
const WARNING_NO_FACE: &str = "当前画面未检测到人脸，可使用冻结画笔手动涂抹";
const WARNING_NO_ORGANS: &str = "当前画面未检测到五官，可使用冻结画笔手动涂抹";
const WARNING_NO_BACKGROUND: &str = "当前画面未检测到背景，可使用冻结画笔手动涂抹";
const WARNING_NO_PERSON: &str = "当前画面未检测到人物，可使用冻结画笔手动涂抹";

#[derive(serde::Deserialize)]
#[serde(tag = "action", rename_all = "camelCase")]
enum LiquifyCmd {
    BeginSession { #[serde(default)] crop: Option<CropSettings> },
    CommitSession,
    CancelSession,
    BeginStroke { #[serde(default)] crop: Option<CropSettings> },
    Dab { dab: liquify::LiquifyDab, #[serde(default)] crop: Option<CropSettings> },
    Dabs { dabs: Vec<liquify::LiquifyDab>, #[serde(default)] crop: Option<CropSettings> },
    SetPinEdges { #[serde(rename = "pinEdges")] pin_edges: bool },
    SetCompare { held: bool },
    FreezeFace { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
    FreezeOrgans { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
    FreezeBackground { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
    FreezePerson { params: AdjustParams, #[serde(rename = "sourcePath")] source_path: PathBuf },
    InvertFreeze,
    ClearFreeze,
    ScaleWarp { factor: f32 },
    Undo,
    Redo,
    Reset,
    ExportState,
    ImportState { state: Option<String>, #[serde(default)] crop: Option<CropSettings> },
    Status,
}

#[cfg(test)]
pub(super) fn project_liquify_freeze_mask(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
    params: &AdjustParams,
    liquify: &liquify::LiquifyState,
    mask: &[u8],
    mw: u32,
    mh: u32,
) -> Result<(u32, u32, Vec<u8>)> {
    project_liquify_freeze_mask_with_optical(analysis, params, liquify, mask, mw, mh, None)
}

pub(super) fn project_liquify_freeze_mask_with_optical(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
    params: &AdjustParams,
    liquify: &liquify::LiquifyState,
    mask: &[u8],
    mw: u32,
    mh: u32,
    optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
) -> Result<(u32, u32, Vec<u8>)> {
    anyhow::ensure!(
        mw > 0 && mh > 0 && mask.len() == mw as usize * mh as usize,
        "invalid liquify analysis mask"
    );
    let mapper = masks::OutputToSourceMapper::new(analysis, params)?.with_optical(optical);
    let max_edge = analysis
        .source_width
        .max(analysis.source_height)
        .min(FREEZE_PROJECTION_MAX_EDGE)
        .max(1);
    let (width, height) = mapper.output_fit(max_edge, max_edge);
    let mut projected = vec![0; width as usize * height as usize];
    for y in 0..height {
        for x in 0..width {
            let (u, v) = liquify.map_output_norm(
                (x as f32 + 0.5) / width as f32,
                (y as f32 + 0.5) / height as f32,
            );
            let (su, sv) = mapper.map_output_norm(u, v);
            if !(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv) {
                continue;
            }
            let fx = (su * mw as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
            let fy = (sv * mh as f32 - 0.5).clamp(0.0, (mh - 1) as f32);
            let (x0, y0) = (fx.floor() as u32, fy.floor() as u32);
            let (x1, y1) = ((x0 + 1).min(mw - 1), (y0 + 1).min(mh - 1));
            let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
            let read = |x, y| mask[(y * mw + x) as usize] as f32;
            let top = read(x0, y0) * (1.0 - tx) + read(x1, y0) * tx;
            let bot = read(x0, y1) * (1.0 - tx) + read(x1, y1) * tx;
            projected[(y * width + x) as usize] =
                (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok((width, height, projected))
}

impl Session {
    /// Render one edited viewport without the final manual warp. Never publish it as an edit.
    pub fn render_liquify_comparison(
        &mut self,
        recipe: &Recipe,
        job: ViewportJob,
    ) -> Result<ViewportResult> {
        // Move the field, including history, so even its revision survives a failed render.
        let field = std::mem::take(&mut self.tools.liquify);
        let result = self.render_viewport(recipe, job.with_neutral(false), None);
        self.tools.liquify = field;
        result
    }

    /// Restore both project layers together, including history steps with no manual edits.
    pub fn restore_manual_tools(
        &mut self,
        crop: CropSettings,
        liquify: Option<&str>,
        repair: Option<&str>,
    ) -> Result<()> {
        let _lease = self.cancel.enter(None)?;
        let (w, h) = self.cropped_source_dimensions(Some(crop))?;
        // Keep the repair revision monotonic without copying the liquify undo grids.
        let mut staged = self.tools.repair.clone();
        staged.import_state_json(repair).context("恢复图章和修复失败")?;
        self.tools.liquify.import_state_json(w, h, liquify).context("恢复液化失败")?;
        self.tools.repair = staged;
        self.doc.last_crop = Some(crop);
        self.invalidate_global_histogram();
        Ok(())
    }

    fn apply_liquify_crop(&mut self, crop: Option<CropSettings>) -> Result<(u32, u32)> {
        if let Some(c) = crop {
            self.doc.last_crop = Some(c);
        }
        self.cropped_source_dimensions(crop)
    }

    pub fn liquify_command(&mut self, json: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        self.doc.source_dimensions()?;
        let cmd: LiquifyCmd = serde_json::from_str(json).context("parse liquify command")?;
        let revision = self.tools.liquify.revision();
        let mut exported_state: Option<Option<String>> = None;
        let mut warning: Option<String> = None;
        let mut applied: Option<bool> = None;
        match cmd {
            LiquifyCmd::BeginSession { crop } => {
                let (cw, ch) = self.apply_liquify_crop(crop)?;
                self.tools.liquify.begin_session(cw, ch);
            }
            LiquifyCmd::CommitSession => self.tools.liquify.commit_session(),
            LiquifyCmd::CancelSession => {
                self.tools.liquify.cancel_session();
            }
            LiquifyCmd::BeginStroke { crop } => {
                let (cw, ch) = self.apply_liquify_crop(crop)?;
                self.tools.liquify.begin_stroke(cw, ch);
            }
            LiquifyCmd::Dab { dab, crop } => {
                let (cw, ch) = self.apply_liquify_crop(crop)?;
                self.tools.liquify.apply_dab(cw, ch, &dab);
            }
            LiquifyCmd::Dabs { dabs, crop } => {
                let (cw, ch) = self.apply_liquify_crop(crop)?;
                self.tools.liquify.apply_dabs(cw, ch, &dabs);
            }
            LiquifyCmd::SetPinEdges { pin_edges } => self.tools.liquify.set_pin_edges(pin_edges),
            LiquifyCmd::SetCompare { held } => self.tools.liquify.set_compare(held),
            LiquifyCmd::FreezeFace { params, source_path } => {
                self.apply_freeze_preset(&params, &source_path, masks::build_face_freeze_mask, WARNING_NO_FACE, &mut warning)?;
            }
            LiquifyCmd::FreezeOrgans { params, source_path } => {
                self.apply_freeze_preset(&params, &source_path, masks::build_organs_freeze_mask, WARNING_NO_ORGANS, &mut warning)?;
            }
            LiquifyCmd::FreezeBackground { params, source_path } => {
                self.apply_freeze_preset(&params, &source_path, masks::build_background_freeze_mask, WARNING_NO_BACKGROUND, &mut warning)?;
            }
            LiquifyCmd::FreezePerson { params, source_path } => {
                self.apply_freeze_preset(&params, &source_path, masks::build_person_freeze_mask, WARNING_NO_PERSON, &mut warning)?;
            }
            LiquifyCmd::InvertFreeze => {
                let (cw, ch) = self.cropped_source_dimensions(None)?;
                self.tools.liquify.invert_freeze(cw, ch);
            }
            LiquifyCmd::ClearFreeze => self.tools.liquify.clear_freeze(),
            LiquifyCmd::ScaleWarp { factor } => self.tools.liquify.scale_warp(factor),
            LiquifyCmd::Undo => applied = Some(self.tools.liquify.undo()),
            LiquifyCmd::Redo => applied = Some(self.tools.liquify.redo()),
            LiquifyCmd::Reset => self.tools.liquify.clear(),
            LiquifyCmd::ExportState => exported_state = Some(self.tools.liquify.export_state_json()),
            LiquifyCmd::ImportState { state, crop } => {
                let (cw, ch) = self.cropped_source_dimensions(crop)?;
                self.tools.liquify.import_state_json(cw, ch, state.as_deref())?;
                if let Some(c) = crop {
                    self.doc.last_crop = Some(c);
                }
            }
            LiquifyCmd::Status => {}
        }
        if revision != self.tools.liquify.revision() {
            self.invalidate_global_histogram();
        }
        self.build_liquify_status_payload(applied, exported_state, warning)
    }

    fn apply_freeze_preset(
        &mut self,
        params: &AdjustParams,
        source_path: &Path,
        build_mask: fn(&pm_ai::analyzer::PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)>,
        missing_warning: &'static str,
        warning: &mut Option<String>,
    ) -> Result<()> {
        if !self.freeze_liquify_analysis(params, source_path, build_mask)? {
            *warning = Some(missing_warning.into());
        }
        Ok(())
    }

    fn freeze_liquify_analysis(
        &mut self,
        params: &AdjustParams,
        source_path: &Path,
        build_mask: fn(&pm_ai::analyzer::PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)>,
    ) -> Result<bool> {
        if self.doc.path.as_deref() != Some(source_path) {
            bail!("liquify freeze source no longer matches the request");
        }
        if self.doc.analysis.is_none() {
            let _foreground = self.warmup.enter();
            let job = self.prepare_local_masks(false).context("准备液化保护识别失败")?;
            let outcome = Self::run_prepared_analysis(job).context("液化保护识别失败")?;
            self.commit_prepared_analysis(outcome.clone())?;
            outcome.persist();
        }
        let Some(analysis) = self.doc.analysis.as_deref() else {
            return Ok(false);
        };
        let Some((mw, mh, mask)) = build_mask(analysis) else {
            return Ok(false);
        };
        let optical = self.resolve_optical_lut_for_params(params);
        let (width, height, projected) = project_liquify_freeze_mask_with_optical(
            analysis,
            params,
            &self.tools.liquify,
            &mask,
            mw,
            mh,
            optical,
        )?;
        // A crop can exclude the entire detected subject. Do not push an empty freeze step.
        if !projected.iter().any(|&alpha| alpha > FREEZE_ALPHA_MIN_ACTIVE) {
            return Ok(false);
        }
        let (cw, ch) = self.cropped_source_dimensions(Some(params.crop))?;
        self.doc.last_crop = Some(params.crop);
        Ok(self.tools.liquify.freeze_from_mask(cw, ch, &projected, width, height, false))
    }

    fn build_liquify_status_payload(
        &self,
        applied: Option<bool>,
        exported_state: Option<Option<String>>,
        warning: Option<String>,
    ) -> Result<String> {
        let (fw, fh) = self.tools.liquify.field_dimensions();
        let mut payload = serde_json::json!({
            "active": self.tools.liquify.is_active(),
            "hasFreeze": self.tools.liquify.has_freeze_mask(),
            "canUndo": self.tools.liquify.can_undo(),
            "canRedo": self.tools.liquify.can_redo(),
            "undoDepth": self.tools.liquify.undo_depth(),
            "redoDepth": self.tools.liquify.redo_depth(),
            "revision": self.tools.liquify.revision(),
            "width": fw,
            "height": fh,
            "pinEdges": self.tools.liquify.pin_edges(),
        });
        if let Some(v) = applied {
            payload["applied"] = serde_json::Value::Bool(v);
        }
        if let Some(st) = exported_state {
            payload["state"] = serde_json::to_value(st)?;
        }
        if let Some(w) = warning {
            payload["warning"] = serde_json::Value::String(w);
        }
        Ok(payload.to_string())
    }

    pub fn liquify_freeze_overlay(&self, source_path: &Path) -> Result<Option<OverlayFrame>> {
        let _lease = self.cancel.enter(None)?;
        if self.doc.path.as_deref() != Some(source_path) {
            bail!("liquify overlay source no longer matches the request");
        }
        // The field is applied after recipe geometry; its mask is already in edited-output UV space.
        Ok(self
            .tools
            .liquify
            .freeze_overlay_rgba()
            .map(|(width, height, rgba)| OverlayFrame { width, height, rgba }))
    }

    /// Export the backend displacement field for UI mesh lines only.
    pub fn liquify_warp_grid(&self, max_edge: u32) -> Result<Option<(u32, u32, Vec<f32>)>> {
        let _lease = self.cancel.enter(None)?;
        Ok(self.tools.liquify.export_warp_grid(max_edge))
    }
}
