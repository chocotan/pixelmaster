//! Independent 11-ID local segmentation executor, with no 29-class mask reuse.
//!
//! Only class IDs 5/6 have an evidenced protection consumer; no other anatomical
//! names are assigned. Portable bbox sampling does not claim identical host crop
//! rounding or teacher OpenCV resize. Inventory and upper-level fusion are external.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};

use crate::{
    body_shaping_local_v1_inputs::{
        mask_dimensions, prepare_local_inputs, PreparedLocalInputs, HEIGHT, MAX_MASK_SIDE, WIDTH,
    },
    session::{pm_session, pm_session_cpu},
};

pub const MODEL_FILENAME: &str = "body_shaping_local_v1.onnx";
pub const INPUT_VERSION: &str = crate::body_shaping_local_v1_inputs::VERSION;
pub const CLASSES: usize = 11;
const AREA: usize = HEIGHT * WIDTH;
const INPUT_SHAPE: [i64; 4] = [1, 3, HEIGHT as i64, WIDTH as i64];
const OUTPUT_SHAPE: [i64; 4] = [1, CLASSES as i64, HEIGHT as i64, WIDTH as i64];

/// Rectangle mask in the local model's independent original 11-ID vocabulary.
#[derive(Debug, Clone)]
pub struct LocalBodyShapingMask {
    /// Aspect-preserving max-side-512 dimensions; small source crops stay small.
    pub width: u32,
    pub height: u32,
    /// Row-major width*height; encoded_label = class_id * 10 (0,10,...,100).
    pub encoded_labels: Vec<u8>,
    pub roi_origin: [f32; 2],
    /// Source pixels per mask pixel, separately crop.width/mw and crop.height/mh.
    pub source_from_mask: [f32; 2],
    /// Dimensions of the source coordinate system, including after rescaling.
    pub source_width: u32,
    pub source_height: u32,
}

impl LocalBodyShapingMask {
    pub fn input_version(&self) -> &'static str {
        INPUT_VERSION
    }

    /// Pure postprocess: first maximum wins, including negative logits and ties.
    /// Nearest indices are floor(mx*384/mw), floor(my*512/mh).
    pub fn from_logits(
        prepared: &PreparedLocalInputs,
        shape: &[i64],
        logits: &[f32],
    ) -> Result<Self> {
        ensure!(
            shape == OUTPUT_SHAPE,
            "body_shaping_local_v1 logits must be F32 {OUTPUT_SHAPE:?}, got {shape:?}"
        );
        ensure!(
            logits.len() == CLASSES * AREA,
            "body_shaping_local_v1 logits length mismatch"
        );
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "local logits contain non-finite values"
        );
        validate_prepared_geometry(prepared)?;
        let mut classes = vec![0u8; AREA];
        for (index, class) in classes.iter_mut().enumerate() {
            let mut best = logits[index];
            for candidate in 1..CLASSES {
                let value = logits[candidate * AREA + index];
                if value > best {
                    best = value;
                    *class = candidate as u8;
                }
            }
        }
        let (mw, mh) = (prepared.mask_width, prepared.mask_height);
        let mut encoded_labels = vec![0u8; mw * mh];
        for y in 0..mh {
            for x in 0..mw {
                encoded_labels[y * mw + x] =
                    classes[(y * HEIGHT / mh) * WIDTH + x * WIDTH / mw] * 10;
            }
        }
        Ok(Self {
            width: mw as u32,
            height: mh as u32,
            encoded_labels,
            roi_origin: prepared.roi_origin,
            source_from_mask: prepared.source_from_mask,
            source_width: prepared.source_width as u32,
            source_height: prepared.source_height as u32,
        })
    }

    /// Validate public mutable data before accepting a mask from another caller.
    pub fn validate(&self) -> Result<()> {
        self.validate_geometry()?;
        ensure!(
            self.encoded_labels.iter().all(|&v| v <= 100 && v % 10 == 0),
            "local labels must encode class IDs 0..10 as class*10"
        );
        Ok(())
    }

    fn validate_geometry(&self) -> Result<()> {
        ensure!(
            self.width > 0
                && self.height > 0
                && self.width <= MAX_MASK_SIDE as u32
                && self.height <= MAX_MASK_SIDE as u32
                && self.encoded_labels.len() == self.width as usize * self.height as usize,
            "local mask requires complete positive dimensions with maximum side 512"
        );
        ensure!(
            self.source_width > 0 && self.source_height > 0,
            "local source dimensions must be positive"
        );
        ensure!(
            self.roi_origin.iter().all(|v| v.is_finite())
                && self
                    .source_from_mask
                    .iter()
                    .all(|v| v.is_finite() && *v > 0.0),
            "local geometry requires finite origins and positive finite axis steps"
        );
        Ok(())
    }

    /// Psource = Pmask * source_from_mask + roi_origin, without clipping.
    pub fn source_from_local(&self, x: f32, y: f32) -> Result<(f32, f32)> {
        self.validate_geometry()?;
        ensure!(
            x.is_finite() && y.is_finite(),
            "local mask coordinates must be finite"
        );
        let source = (
            (f64::from(x) * f64::from(self.source_from_mask[0]) + f64::from(self.roi_origin[0]))
                as f32,
            (f64::from(y) * f64::from(self.source_from_mask[1]) + f64::from(self.roi_origin[1]))
                as f32,
        );
        ensure!(
            source.0.is_finite() && source.1.is_finite(),
            "local source coordinate overflow"
        );
        Ok(source)
    }

    /// Floor-sample source coordinates. Outside source or the mask returns None.
    /// Call validate() at ingress after public data mutation; sampling stays O(1).
    pub fn sample_source_class(&self, x: f32, y: f32) -> Result<Option<u8>> {
        self.validate_geometry()?;
        ensure!(
            x.is_finite() && y.is_finite(),
            "source mask coordinates must be finite"
        );
        let (x, y) = (f64::from(x), f64::from(y));
        if x < 0.0
            || y < 0.0
            || x >= f64::from(self.source_width)
            || y >= f64::from(self.source_height)
        {
            return Ok(None);
        }
        let u = (x - f64::from(self.roi_origin[0])) / f64::from(self.source_from_mask[0]);
        let v = (y - f64::from(self.roi_origin[1])) / f64::from(self.source_from_mask[1]);
        if u < 0.0 || v < 0.0 || u >= f64::from(self.width) || v >= f64::from(self.height) {
            return Ok(None);
        }
        let label =
            self.encoded_labels[v.floor() as usize * self.width as usize + u.floor() as usize];
        ensure!(
            label <= 100 && label % 10 == 0,
            "invalid local encoded class label"
        );
        Ok(Some(label / 10))
    }

    /// Only IDs 5/6 have evidenced protection behavior; no further names inferred.
    pub fn is_protected_at_source(&self, x: f32, y: f32) -> Result<bool> {
        Ok(matches!(self.sample_source_class(x, y)?, Some(5 | 6)))
    }

    /// Scale source geometry independently on each axis, retaining all labels.
    /// Source dimensions round to nearest integer. Errors leave the mask intact.
    pub fn scale_to_source(&mut self, sx: f32, sy: f32) -> Result<()> {
        self.validate()?;
        ensure!(
            sx.is_finite() && sy.is_finite() && sx > 0.0 && sy > 0.0,
            "local source scales must be positive and finite"
        );
        let mut origin = self.roi_origin;
        let mut steps = self.source_from_mask;
        for (axis, factor) in [sx, sy].into_iter().enumerate() {
            origin[axis] = (f64::from(origin[axis]) * f64::from(factor)) as f32;
            steps[axis] = (f64::from(steps[axis]) * f64::from(factor)) as f32;
        }
        let width = (f64::from(self.source_width) * f64::from(sx)).round();
        let height = (f64::from(self.source_height) * f64::from(sy)).round();
        ensure!(
            origin.iter().all(|v| v.is_finite())
                && steps.iter().all(|v| v.is_finite() && *v > 0.0)
                && width >= 1.0
                && width <= f64::from(u32::MAX)
                && height >= 1.0
                && height <= f64::from(u32::MAX),
            "local scaled source geometry is not representable"
        );
        self.roi_origin = origin;
        self.source_from_mask = steps;
        self.source_width = width as u32;
        self.source_height = height as u32;
        Ok(())
    }
}

pub struct BodyShapingLocalV1 {
    session: Session,
}

impl BodyShapingLocalV1 {
    pub(crate) fn session(&self) -> &Session { &self.session }

    pub fn new(model_path: &str) -> Result<Self> {
        check_filename(model_path)?;
        Self::from_session(pm_session(model_path)?)
    }
    pub fn new_cpu(model_path: &str) -> Result<Self> {
        check_filename(model_path)?;
        Self::from_session(pm_session_cpu(model_path)?)
    }
    pub(crate) fn from_session(session: Session) -> Result<Self> {
        ensure!(
            session.inputs().len() == 1 && session.outputs().len() == 1,
            "body_shaping_local_v1 requires exactly image -> logits"
        );
        let input = &session.inputs()[0];
        check_tensor(input.name(), input.dtype(), "image", &INPUT_SHAPE)?;
        let output = &session.outputs()[0];
        check_tensor(output.name(), output.dtype(), "logits", &OUTPUT_SHAPE)?;
        Ok(Self { session })
    }

    /// Actual execution always uses batch 1, even with dynamic batch metadata.
    pub fn infer(
        &mut self,
        image: &image::RgbImage,
        bbox: [f32; 4],
    ) -> Result<LocalBodyShapingMask> {
        let prepared = prepare_local_inputs(
            image.as_raw(),
            image.width() as usize,
            image.height() as usize,
            bbox,
        )?;
        let image =
            TensorRef::from_array_view(([1usize, 3, HEIGHT, WIDTH], prepared.image.as_slice()))
                .context("body_shaping_local_v1 image tensor")?;
        crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["image" => image],
            |e| anyhow::anyhow!("body_shaping_local_v1 run: {e:?}"),
            |outputs| {
                ensure!(
                    outputs.len() == 1,
                    "body_shaping_local_v1 requires exactly one output"
                );
                let (shape, logits) = outputs
                    .get("logits")
                    .context("body_shaping_local_v1 missing logits")?
                    .try_extract_tensor::<f32>()
                    .context("body_shaping_local_v1 logits must be F32")?;
                LocalBodyShapingMask::from_logits(&prepared, shape, logits)
            },
        )
    }
}

fn check_filename(path: &str) -> Result<()> {
    ensure!(
        Path::new(path).file_name().and_then(|v| v.to_str()) == Some(MODEL_FILENAME),
        "body_shaping_local_v1 requires {MODEL_FILENAME}"
    );
    Ok(())
}
fn check_tensor(
    name: &str,
    dtype: &ValueType,
    expected_name: &str,
    expected_shape: &[i64],
) -> Result<()> {
    ensure!(
        name == expected_name,
        "local tensor must be named {expected_name}, got {name}"
    );
    ensure!(
        matches!(dtype,ValueType::Tensor { ty,shape,.. }
        if *ty == TensorElementType::Float32 && shape.len() == expected_shape.len()
            && shape.iter().zip(expected_shape).enumerate().all(|(axis,(actual,expected))|
                actual == expected || (axis == 0 && *actual == -1))),
        "local {name} must be F32 {expected_shape:?} with only batch dynamic, got {dtype:?}"
    );
    Ok(())
}
fn validate_prepared_geometry(prepared: &PreparedLocalInputs) -> Result<()> {
    ensure!(
        prepared.source_width > 0
            && prepared.source_height > 0
            && prepared.source_width <= i32::MAX as usize
            && prepared.source_height <= i32::MAX as usize,
        "local prepared source dimensions must be positive i32"
    );
    let (x, y, w, h) = prepared.crop;
    ensure!(
        x >= 0
            && y >= 0
            && w > 0
            && h > 0
            && i64::from(x) + i64::from(w) <= prepared.source_width as i64
            && i64::from(y) + i64::from(h) <= prepared.source_height as i64,
        "local prepared rectangle must be inside the source"
    );
    let (mw, mh) = mask_dimensions(w, h);
    ensure!(
        (prepared.mask_width, prepared.mask_height) == (mw, mh)
            && prepared.source_from_mask
                == [
                    (f64::from(w) / mw as f64) as f32,
                    (f64::from(h) / mh as f64) as f32
                ]
            && prepared.roi_origin == [x as f32, y as f32],
        "local prepared geometry must match its rectangle"
    );
    Ok(())
}

// Cargo's isolated CPU harness points its lib path here; no generated Rust source.
// Compile the real loader and its manifest dependency, but never initialize ORT.
#[cfg(test)]
#[allow(dead_code)]
#[path = "body_shaping_local_v1_inputs.rs"]
mod body_shaping_local_v1_inputs;
#[cfg(test)]
#[allow(dead_code)]
#[path = "model_manifest.rs"]
mod model_manifest;
#[cfg(test)]
#[allow(dead_code)]
#[path = "session.rs"]
mod session;

#[cfg(test)]
mod tests {
    use super::*;
    use ort::value::{Shape, SymbolicDimensions};

    fn prepared(w: i32, h: i32) -> PreparedLocalInputs {
        let (mw, mh) = mask_dimensions(w, h);
        PreparedLocalInputs {
            image: Vec::new(),
            crop: (8, 16, w, h),
            mask_width: mw,
            mask_height: mh,
            source_from_mask: [
                (f64::from(w) / mw as f64) as f32,
                (f64::from(h) / mh as f64) as f32,
            ],
            roi_origin: [8.0, 16.0],
            source_width: 2048,
            source_height: 2048,
        }
    }
    fn mask(w: i32, h: i32) -> LocalBodyShapingMask {
        let mut logits = vec![-10.0; CLASSES * AREA];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                logits[((x + y) % CLASSES) * AREA + y * WIDTH + x] = -1.0;
            }
        }
        LocalBodyShapingMask::from_logits(&prepared(w, h), &OUTPUT_SHAPE, &logits).unwrap()
    }
    fn dtype(ty: TensorElementType, shape: &[i64]) -> ValueType {
        ValueType::Tensor {
            ty,
            shape: Shape::new(shape.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(shape.len()),
        }
    }

    #[test]
    fn metadata_accepts_only_static_one_or_dynamic_batch_and_exact_abi() {
        for (name, shape) in [("image", INPUT_SHAPE), ("logits", OUTPUT_SHAPE)] {
            for batch in [1, -1] {
                let mut actual = shape;
                actual[0] = batch;
                let ty = dtype(TensorElementType::Float32, &actual);
                assert!(check_tensor(name, &ty, name, &shape).is_ok());
                assert!(check_tensor("wrong", &ty, name, &shape).is_err());
            }
            for axis in 0..4 {
                for value in [0, 2, -2, -1] {
                    if axis == 0 && value == -1 {
                        continue;
                    }
                    let mut actual = shape;
                    actual[axis] = value;
                    assert!(check_tensor(
                        name,
                        &dtype(TensorElementType::Float32, &actual),
                        name,
                        &shape
                    )
                    .is_err());
                }
            }
            assert!(check_tensor(
                name,
                &dtype(TensorElementType::Float16, &shape),
                name,
                &shape
            )
            .is_err());
            assert!(check_tensor(
                name,
                &dtype(TensorElementType::Float32, &shape[1..]),
                name,
                &shape
            )
            .is_err());
        }
        assert!(check_filename("models/body_shaping_local_v1.onnx").is_ok());
        assert!(check_filename("body_shaping_v1.onnx").is_err());
        assert!(check_filename("body_shaping_local_v1.onnx.bak").is_err());
    }

    #[test]
    fn negative_logits_ties_and_nearest_rectangle_mapping() {
        for (w, h) in [(1001, 333), (99, 87), (1, 1), (1, 1001), (512, 512)] {
            let mask = mask(w, h);
            mask.validate().unwrap();
            let (mw, mh) = (mask.width as usize, mask.height as usize);
            for y in 0..mh {
                for x in 0..mw {
                    assert_eq!(
                        mask.encoded_labels[y * mw + x],
                        (((x * WIDTH / mw + y * HEIGHT / mh) % CLASSES) * 10) as u8
                    );
                }
            }
        }
        let mut logits = vec![-5.0; CLASSES * AREA];
        logits[5 * AREA..6 * AREA].fill(-1.0);
        logits[6 * AREA..7 * AREA].fill(-1.0);
        let tied =
            LocalBodyShapingMask::from_logits(&prepared(99, 87), &OUTPUT_SHAPE, &logits).unwrap();
        assert!(tied.encoded_labels.iter().all(|&v| v == 50));
        logits.fill(-f32::MAX);
        let tied =
            LocalBodyShapingMask::from_logits(&prepared(1, 1), &OUTPUT_SHAPE, &logits).unwrap();
        assert_eq!(tied.encoded_labels, vec![0]);
    }

    #[test]
    fn invalid_logits_and_geometry_are_errors() {
        let mut logits = vec![0.0; CLASSES * AREA];
        for shape in [
            [2, 11, 512, 384],
            [-1, 11, 512, 384],
            [1, 29, 512, 384],
            [1, 11, 384, 512],
        ] {
            assert!(LocalBodyShapingMask::from_logits(&prepared(99, 87), &shape, &logits).is_err());
        }
        assert!(LocalBodyShapingMask::from_logits(
            &prepared(99, 87),
            &OUTPUT_SHAPE,
            &logits[..logits.len() - 1]
        )
        .is_err());
        logits.push(0.0);
        assert!(
            LocalBodyShapingMask::from_logits(&prepared(99, 87), &OUTPUT_SHAPE, &logits).is_err()
        );
        logits.pop();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let last = logits.len() - 1;
            logits[last] = value;
            assert!(
                LocalBodyShapingMask::from_logits(&prepared(99, 87), &OUTPUT_SHAPE, &logits)
                    .is_err()
            );
        }
        logits.fill(0.0);
        for axis in 0..2 {
            let mut bad = prepared(99, 87);
            bad.source_from_mask[axis] = f32::NAN;
            assert!(LocalBodyShapingMask::from_logits(&bad, &OUTPUT_SHAPE, &logits).is_err());
        }
        let mut bad = prepared(99, 87);
        bad.crop.0 = -1;
        assert!(LocalBodyShapingMask::from_logits(&bad, &OUTPUT_SHAPE, &logits).is_err());
        let mut bad = prepared(99, 87);
        bad.mask_width += 1;
        assert!(LocalBodyShapingMask::from_logits(&bad, &OUTPUT_SHAPE, &logits).is_err());
        let mut bad = mask(99, 87);
        bad.encoded_labels[0] = 51;
        assert!(bad.validate().is_err());
        bad.encoded_labels.clear();
        assert!(bad.sample_source_class(8.0, 16.0).is_err());
    }

    #[test]
    fn source_sampling_protects_only_5_6_and_scales_axes_independently() {
        let mut mask = mask(99, 87);
        for x in 0..32 {
            let class = ((x * WIDTH / 99) % CLASSES) as u8;
            assert_eq!(
                mask.sample_source_class((x + 8) as f32, 16.0).unwrap(),
                Some(class)
            );
            assert_eq!(
                mask.is_protected_at_source((x + 8) as f32, 16.0).unwrap(),
                class == 5 || class == 6
            );
        }
        for (x, y) in [(7.0, 16.0), (107.0, 16.0), (8.0, 103.0), (2048.0, 16.0)] {
            assert_eq!(mask.sample_source_class(x, y).unwrap(), None);
        }
        assert!(mask.sample_source_class(f32::NAN, 0.0).is_err());
        let class = mask.sample_source_class(12.25, 24.25).unwrap();
        let labels = mask.encoded_labels.clone();
        mask.scale_to_source(2.0, 3.0).unwrap();
        assert_eq!(mask.roi_origin, [16.0, 48.0]);
        assert_eq!(mask.source_from_mask, [2.0, 3.0]);
        assert_eq!((mask.source_width, mask.source_height), (4096, 6144));
        assert_eq!(mask.encoded_labels, labels);
        assert_eq!(mask.sample_source_class(24.5, 72.75).unwrap(), class);
        assert_eq!(mask.source_from_local(4.0, 8.0).unwrap(), (24.0, 72.0));
        let before = mask.clone();
        for (sx, sy) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (1.0, f32::NAN),
            (f32::MAX, 1.0),
            (f32::MIN_POSITIVE, 1.0),
        ] {
            assert!(mask.scale_to_source(sx, sy).is_err());
            assert_eq!(mask.roi_origin, before.roi_origin);
            assert_eq!(mask.source_from_mask, before.source_from_mask);
            assert_eq!(
                (mask.source_width, mask.source_height),
                (before.source_width, before.source_height)
            );
        }
        let large = self::mask(1001, 333);
        assert_ne!(large.source_from_mask[0], large.source_from_mask[1]);
        assert_eq!((large.width, large.height), (512, 170));
    }
}
