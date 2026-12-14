//! Request-local, single-writer proxy outputs. Only the final join edits source geometry.

use super::*;
use anyhow::ensure;
use std::{borrow::Cow, sync::OnceLock};

mod schedule;
use schedule::Node;

struct People {
    faces: Vec<Face>,
    poses: Vec<PoseInstance>,
}

struct Bank<'a> {
    pixels: Option<Cow<'a, [u8]>>,
    slots: [i32; 4],
}

#[derive(Default)]
struct Ports<'a> {
    proxy: OnceLock<image::RgbImage>,
    detected: OnceLock<Vec<Face>>,
    conditions: OnceLock<Vec<Option<BodyConditionPrediction>>>,
    raw_poses: OnceLock<Vec<PoseInstance>>,
    people: OnceLock<People>,
    bank: OnceLock<Bank<'a>>,
    landmarks: OnceLock<Vec<Face>>,
    cranial: OnceLock<Vec<Face>>,
    faces: OnceLock<Vec<Face>>,
    face_flows: OnceLock<Vec<Option<FaceFlowField>>>,
    smooth_flows: OnceLock<Vec<Option<FaceFlowField>>>,
    body_flows: OnceLock<Vec<Option<FaceFlowField>>>,
    materials: OnceLock<Vec<BodyShapingPersonMaterial>>,
    previews: OnceLock<[Option<Vec<u8>>; 4]>,
}

impl NativePhotoAnalyzer {
    pub(super) fn run_plan(
        &self,
        decoded: &pm_engine::DecodedImage,
        scope: AnalysisScope,
        base: Option<&PhotoAnalysis>,
    ) -> Result<PhotoAnalysis> {
        let proxy = analysis_proxy(decoded)?;
        let (width, height) = proxy.dimensions();
        let transform = ProxyTransform::new(decoded.width, decoded.height, width, height);
        let mut ports = Ports { proxy: OnceLock::from(proxy), ..Ports::default() };
        let mut ready = vec!["proxy"];
        let mut targets = Vec::new();

        // A failed round trip discards the entire seed; never mix two pose assignments.
        let upgrade = base.and_then(|base| {
            if (base.source_width, base.source_height) != (decoded.width, decoded.height)
                || (base.proxy_width, base.proxy_height) != (width, height)
                || width <= 1 || height <= 1
            {
                return None;
            }
            let poses = base.context.poses.iter()
                .map(|pose| transform.pose_to_proxy_exact(pose)).collect::<Option<Vec<_>>>()?;
            let faces: Vec<_> = base.context.faces.iter()
                .map(|face| transform.face_to_proxy(face)).collect();
            ports.detected = OnceLock::from(faces.clone());
            ports.people = OnceLock::from(People { faces, poses });
            ports.bank = OnceLock::from(Bank {
                pixels: base.local_tone_bank.as_deref().map(Cow::Borrowed),
                slots: base.slot_faces,
            });
            ready.extend(["detected", "people", "bank"]);
            Some(base)
        });
        if upgrade.is_none() {
            targets.extend(["people", "bank", "faces", "face_flows", "smooth_flows", "previews"]);
        }
        if scope.includes_body_shaping() {
            targets.extend(["body_flows", "materials"]);
        }

        // The same identifiers declare edges and bind the typed, immutable inputs.
        macro_rules! node {
            ($out:ident($($input:ident),+) => $body:expr) => {
                Node {
                    output: stringify!($out),
                    inputs: &[$(stringify!($input)),+],
                    run: Box::new(|| {
                        $(let $input = ports.$input.get().context(concat!("missing ", stringify!($input)))?;)+
                        let value: Result<_> = $body;
                        ports.$out.set(value?).map_err(|_| {
                            anyhow::anyhow!("duplicate analysis write: {}", stringify!($out))
                        })
                    }),
                }
            };
        }

        // Declaration order breaks ties for serial execution and concurrent failures.
        let nodes = vec![
            node!(detected(proxy) => with_model!(self, Scrfd, |model| model.detect(proxy))?
                .context("required SCRFD model unavailable")),
            node!(conditions(proxy, detected) => self.infer_body_conditions(proxy, detected)),
            node!(raw_poses(proxy) => Ok(with_model!(self, Pose, |model| {
                Ok(optional(AnalysisModelKind::Pose, None, model.detect(proxy)).unwrap_or_default())
            })?.unwrap_or_default())),
            node!(people(detected, raw_poses) => {
                let (mut faces, mut poses) = (detected.clone(), raw_poses.clone());
                pose::associate_faces(&mut faces, &mut poses);
                Ok(People { faces, poses })
            }),
            node!(bank(proxy, people) => {
                let (pixels, slots) = self.parse_bank(proxy, &people.faces, &people.poses)?;
                Ok(Bank { pixels: pixels.map(Cow::Owned), slots })
            }),
            node!(landmarks(proxy, detected) => self.infer_landmarks(proxy, detected)),
            node!(cranial(proxy, detected) => self.infer_cranial_landmarks(proxy, detected)),
            node!(faces(people, landmarks, cranial) => {
                // Merge by SCRFD index before alignment, keeping the association's person_id.
                ensure!(people.faces.len() == landmarks.len() && landmarks.len() == cranial.len(),
                    "analysis face index mismatch");
                let mut faces = people.faces.clone();
                for ((face, lm), head) in faces.iter_mut().zip(landmarks).zip(cranial) {
                    face.landmarks.clone_from(&lm.landmarks);
                    face.regions.clone_from(&lm.regions);
                    face.landmarks_194.clone_from(&head.landmarks_194);
                    face.pose_euler.clone_from(&head.pose_euler);
                }
                Ok(faces)
            }),
            node!(face_flows(proxy, faces) => self.infer_face_flows(proxy, faces)),
            node!(smooth_flows(proxy, faces, bank) => self.infer_face_smooth_flows(
                proxy, faces, bank.pixels.as_deref(), bank.slots,
            )),
            node!(body_flows(proxy, people, bank) => self.infer_body_slim_flows(
                proxy, &people.poses, bank.pixels.as_deref(), bank.slots,
            )),
            node!(materials(proxy, people, conditions) => self.infer_body_shaping_materials(
                proxy, &people.poses, conditions,
            )),
            node!(previews(proxy, faces, bank) => Ok(slot_previews(proxy, faces, bank.slots))),
        ];
        let parallel = scope == AnalysisScope::Base && self.provider.parallel_ready();
        schedule::execute(nodes, ready, &targets, parallel)?;

        let (mut body_slim_flows, mut body_shaping_materials) = if scope.includes_body_shaping() {
            (
                ports.body_flows.into_inner().context("missing body flows")?,
                ports.materials.into_inner().context("missing body materials")?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        for flow in body_slim_flows.iter_mut().flatten() {
            flow.scale_to_source(transform.scale_x, transform.scale_y);
        }
        let mut people = ports.people.into_inner().context("missing associated people")?;
        let source_poses = if let Some(base) = upgrade {
            &base.context.poses
        } else {
            for pose in &mut people.poses {
                transform.pose_to_source(pose);
            }
            &people.poses
        };
        scale_body_shaping_materials(
            &mut body_shaping_materials, source_poses, transform, decoded.width, decoded.height,
        )?;
        body_shaping_materials::validate_materials(
            &body_shaping_materials, source_poses, decoded.width, decoded.height, width, height,
        )?;
        if let Some(base) = upgrade {
            let mut upgraded = base.clone();
            upgraded.body_slim_flows = body_slim_flows;
            upgraded.body_shaping_materials = body_shaping_materials;
            return Ok(upgraded);
        }

        let mut faces = ports.faces.into_inner().context("missing merged faces")?;
        for face in &mut faces {
            transform.face_to_source(face);
        }
        let mut face_flows = ports.face_flows.into_inner().context("missing face flows")?;
        let mut face_smooth_flows = ports.smooth_flows.into_inner().context("missing smooth flows")?;
        for flow in face_flows.iter_mut().chain(&mut face_smooth_flows).flatten() {
            flow.scale_to_source(transform.scale_x, transform.scale_y);
        }
        let bank = ports.bank.into_inner().context("missing semantic bank")?;
        Ok(PhotoAnalysis {
            context: AIContext {
                faces,
                poses: people.poses,
                model: MODEL_REVISION.into(),
                source_key: None,
                identity_ledger: Vec::new(),
            },
            source_width: decoded.width,
            source_height: decoded.height,
            proxy_width: width,
            proxy_height: height,
            person_count: bank.slots.iter().filter(|&&index| index >= 0).count() as u32,
            face_mask_rgba: None,
            local_tone_bank: bank.pixels.map(Cow::into_owned),
            retouch_patches: Vec::new(),
            slot_faces: bank.slots,
            person_previews: ports.previews.into_inner().context("missing previews")?,
            face_flows,
            face_smooth_flows,
            body_slim_flows,
            body_shaping_materials,
        })
    }
}
