//! Stage-shape admission and provider warmup. A requested shape and the fixed
//! shape of the loaded graph are both recorded only after a successful warmup.
use super::{
    inference, teeth, RetouchEndpointModel, RetouchExecutionProvider, RetouchPreset, WarmedShapeKey,
};
use anyhow::{ensure, Result};
use ndarray::Array4;

impl RetouchEndpointModel {
    pub fn is_shape_warmed(&self, height: usize, width: usize) -> bool {
        let Some(ep) = self.execution_provider else {
            return false;
        };
        let channels = self.runtime_input_channels();
        let input_name = self.runtime_input_name();
        self.session.is_some()
            && self.warmed_shapes.keys.contains(&WarmedShapeKey {
                provider: ep.label(),
                channels,
                height,
                width,
                input_name,
            })
    }

    /// Load and prewarm the verified session at its real stage shape without swallowing errors.
    pub fn prewarm(&mut self) -> Result<()> {
        let (h, w) = self.canonical_prewarm_shape();
        self.prewarm_shape(h, w)
    }

    pub fn prewarm_shape(&mut self, height: usize, width: usize) -> Result<()> {
        const MAX_EDGE_EXCLUSIVE: usize = 2048;
        ensure!(
            height > 0 && width > 0 && height.max(width) < MAX_EDGE_EXCLUSIVE,
            "prewarm shape {}x{} exceeds bounded non-speculative startup limit (<2048)",
            width,
            height
        );
        if matches!(
            self.preset,
            RetouchPreset::EyeBag | RetouchPreset::EyeAegyosalSeg
        ) {
            return self.prewarm_qyd_wocan(height, width);
        }
        ensure!(
            self.preset != RetouchPreset::FaceTexturedSmooth
                || (height, width) == self.canonical_prewarm_shape(),
            "FaceTexturedSmooth prewarm shape must be 384x320"
        );
        self.session()?;
        // Do not run the eye-band graph until an eligible face reaches repair.
        if self.native_glasses_input().is_some() {
            return Ok(());
        }
        let fixed_hw = self
            .session
            .as_ref()
            .and_then(|s| inference::session_fixed_input_hw(s));
        let (run_h, run_w) = fixed_hw.unwrap_or((height, width));
        if self.native_teeth_input().is_some() {
            teeth::check_size(run_w, run_h)?;
        }
        let channels = self.runtime_input_channels();
        let input_name = self.runtime_input_name();
        let Some(ep) = self.execution_provider else {
            return Ok(());
        };
        let key = WarmedShapeKey {
            provider: ep.label(),
            channels,
            height,
            width,
            input_name,
        };
        let run_key = WarmedShapeKey {
            height: run_h,
            width: run_w,
            ..key
        };
        if self.warmed_shapes.keys.contains(&key) || self.warmed_shapes.keys.contains(&run_key) {
            self.warmed_shapes.insert(key);
            return Ok(());
        }
        if matches!(
            ep,
            RetouchExecutionProvider::Cuda
                | RetouchExecutionProvider::CoreMl
                | RetouchExecutionProvider::DirectMl
        ) {
            self.prewarm_accelerated(run_key)?;
        }
        self.warmed_shapes.insert(key);
        self.warmed_shapes.insert(run_key);
        Ok(())
    }

    fn prewarm_accelerated(&mut self, shape: WarmedShapeKey) -> Result<()> {
        let WarmedShapeKey {
            provider,
            channels,
            height: run_h,
            width: run_w,
            input_name,
        } = shape;
        let is_ref_affine4 = self.session.as_ref().is_some_and(|s| s.inputs().len() == 4);
        let run_res = if is_ref_affine4 {
            let zeros = |name: &str, channels: usize| {
                ort::value::Value::from_array(Array4::<f32>::zeros((1, channels, run_h, run_w)))
                    .map_err(|e| anyhow::anyhow!("prewarm {name} tensor: {e:?}"))
            };
            let b_rgb = zeros("body_rgb", 3)?;
            let b_msk = zeros("body_mask", 1)?;
            let r_rgb = zeros("ref_rgb", 3)?;
            let r_msk = zeros("ref_mask", 1)?;
            let session = self.session()?;
            let shrink_dev = crate::session::session_cuda_shrink_device(session);
            let run = crate::inference_cancellation::InferenceRun::new_with_cuda(shrink_dev)
                .map_err(|e| anyhow::anyhow!("prewarm run options: {e:?}"))?;
            session
                .run_with_options(
                    ort::inputs![
                        "body_rgb" => b_rgb.view(),
                        "body_mask" => b_msk.view(),
                        "ref_rgb" => r_rgb.view(),
                        "ref_mask" => r_msk.view(),
                    ],
                    &run.options,
                )
                .map(|_| ())
                .map_err(|e| format!("{e:?}"))
        } else {
            let mut dummy = if self.preset == RetouchPreset::FaceTexturedSmooth {
                Array4::<f32>::from_elem((1, channels, run_h, run_w), -1.0)
            } else {
                Array4::<f32>::zeros((1, channels, run_h, run_w))
            };
            if self.preset == RetouchPreset::FaceTexturedSmooth {
                dummy.slice_mut(ndarray::s![0, 3, .., ..]).fill(0.0);
            }
            let value = ort::value::Value::from_array(dummy)
                .map_err(|e| anyhow::anyhow!("prewarm tensor: {e:?}"))?;
            let session = self.session()?;
            let shrink_dev = crate::session::session_cuda_shrink_device(session);
            let run = crate::inference_cancellation::InferenceRun::new_with_cuda(shrink_dev)
                .map_err(|e| anyhow::anyhow!("prewarm run options: {e:?}"))?;
            session
                .run_with_options(ort::inputs![input_name => value.view()], &run.options)
                .map(|_| ())
                .map_err(|e| format!("{e:?}"))
        };
        if let Err(err) = run_res {
            let preset_key = self.preset.key();
            // A failed run invalidates the session and both warmup keys.
            self.unload_session();
            anyhow::bail!(
                "retouch prewarm dummy inference failed for {} ({}x{} {}ch {}): {err}",
                preset_key,
                run_w,
                run_h,
                channels,
                provider
            );
        }

        Ok(())
    }
}
