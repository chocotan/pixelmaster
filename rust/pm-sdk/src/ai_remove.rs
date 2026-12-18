//! AI Object Removal & One-Click Passerby Removal runtime orchestrator for `pm-sdk`.
//!
//! Lazily loads open-source Apache-2.0 ONNX models on demand:
//! - SAM 2 Hiera-Tiny (`sam2_hiera_tiny_encoder.onnx` + `sam2_hiera_tiny_decoder.onnx`)
//! - Depth Anything V2 Small (`depth_anything_v2_small.onnx`)
//! - Big-LaMa 512 (`lama_fp32_512.onnx`)
//! - YOLOv8n-Pose (`yolov8n_pose.onnx`) for multi-person detection (up to 24 people)

mod blend;
mod crop;
mod inpaint;
mod mask;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use image::GrayImage;
use pm_ai::{
    inpaint::LamaInpaint,
    model_paths::ModelCatalogSnapshot,
    passerby::ScoredPerson,
    sam2::{Sam2Embeddings, Sam2Segmenter},
};

pub(crate) use mask::build_subject_protect_mask_with_optical;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubjectProtectMode {
    #[default]
    None,
    Subject,
    SubjectRelated,
}

impl SubjectProtectMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.unwrap_or("none") {
            "subject" => Self::Subject,
            "subject_related" | "subjectRelated" => Self::SubjectRelated,
            _ => Self::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskTarget {
    Object,
    Passerby,
}

impl MaskTarget {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.unwrap_or("object") {
            "passerby" => Self::Passerby,
            _ => Self::Object,
        }
    }
}

#[derive(Default)]
pub(crate) struct AiRemoveRuntime {
    cached_photo_key: Option<(PathBuf, u64)>,
    sam2_emb: Option<Sam2Embeddings>,
    sam2: Option<Sam2Segmenter>,
    sam2_binding: Option<([u8; 32], [u8; 32])>,
    lama: Option<LamaInpaint>,
    lama_binding: Option<[u8; 32]>,
    last_object_mask: Option<GrayImage>,
    object_mask_from_sam2: bool,
    last_passersby: Vec<(ScoredPerson, GrayImage)>,
    passerby_custom_add: Option<GrayImage>,
    passerby_custom_sub: Option<GrayImage>,
}

impl AiRemoveRuntime {
    pub fn bind_photo(&mut self, path: &Path, repair_rev: u64) {
        if !self
            .cached_photo_key
            .as_ref()
            .is_some_and(|(p, rev)| p == path && *rev == repair_rev)
        {
            self.reset_photo();
            self.cached_photo_key = Some((path.to_owned(), repair_rev));
        }
    }

    pub fn reset_photo(&mut self) {
        self.cached_photo_key = None;
        self.sam2_emb = None;
        self.last_object_mask = None;
        self.object_mask_from_sam2 = false;
        self.last_passersby.clear();
        self.passerby_custom_add = None;
        self.passerby_custom_sub = None;
    }

    /// Drop LaMa when VRAM is needed by other pipelines.
    pub fn unload_heavy_models(&mut self) {
        self.lama = None;
        self.lama_binding = None;
    }

    /// Release all cached state and all ONNX Runtime sessions (used on `Session::close`).
    pub fn reset_all(&mut self) {
        self.reset_photo();
        self.sam2 = None;
        self.sam2_binding = None;
        self.lama = None;
        self.lama_binding = None;
    }

    pub fn clear_selection(&mut self) {
        self.last_object_mask = None;
        self.object_mask_from_sam2 = false;
        self.passerby_custom_add = None;
        self.passerby_custom_sub = None;
    }

    pub fn clear_target_mask(&mut self, target: MaskTarget) {
        match target {
            MaskTarget::Object => {
                self.last_object_mask = None;
                self.object_mask_from_sam2 = false;
            }
            MaskTarget::Passerby => {
                self.passerby_custom_add = None;
                self.passerby_custom_sub = None;
            }
        }
    }

    pub fn capabilities(models_dir: Option<&Path>) -> serde_json::Value {
        let catalog = ModelCatalogSnapshot::capture_runtime().ok();
        let has = |key: &str| {
            models_dir
                .zip(catalog.as_ref())
                .is_some_and(|(dir, catalog)| catalog.runtime_path(dir, key).is_ok())
        };
        let lama = has("lama_inpaint");
        let sam2 = has("sam2_encoder") && has("sam2_decoder");
        let depth = has("depth_anything_v2");
        let pose = has("yolov8n_pose");
        serde_json::json!({
            "ready": lama && sam2,
            "lama": lama,
            "sam2": sam2,
            "depth": depth,
            "passerbyReady": lama && sam2 && pose,
        })
    }
}
