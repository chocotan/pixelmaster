//! Request-local, single-writer proxy outputs. Only the final join edits source geometry.

use super::node_cache::{
    digest_bank, digest_conditions, digest_faces, digest_people, digest_person_boxes, NodeFallbackGuard, NodePayload,
};
use super::*;
use crate::person_detector::PersonBox;
use anyhow::ensure;
use std::{borrow::Cow, sync::OnceLock};

mod schedule;
pub use schedule::current_analysis_node;
use schedule::Node;

struct People {
    faces: Vec<Face>,
    poses: Vec<PoseInstance>,
}

struct Bank<'a> {
    pixels: Option<Cow<'a, [u8]>>,
    hat_mask: Option<Cow<'a, [u8]>>,
    fine_masks: body_parser::FineMaskSlots,
    slots: Slots,
}

#[derive(Default)]
struct Ports<'a> {
    proxy: OnceLock<&'a image::RgbImage>,
    detected: OnceLock<Vec<Face>>,
    conditions: OnceLock<Vec<Option<BodyConditionPrediction>>>,
    person_boxes: OnceLock<Vec<PersonBox>>,
    primary_subjects: OnceLock<subjects::Subjects>,
    raw_poses: OnceLock<Vec<PoseInstance>>,
    people: OnceLock<People>,
    bank: OnceLock<Bank<'a>>,
    cranial: OnceLock<Vec<Face>>,
    faces: OnceLock<Vec<Face>>,
    smooth_flows: OnceLock<Vec<Option<FaceFlowField>>>,
    materials: OnceLock<Vec<BodyShapingPersonMaterial>>,
    previews: OnceLock<Previews>,
}

impl NativePhotoAnalyzer {
    /// The flag is true only when all fields preceding the body flows are exact Base clones.
    pub fn run_plan(
        &self,
        input: &mut AnalysisInput<'_>,
        scope: AnalysisScope,
        base: Option<&PhotoAnalysis>,
    ) -> Result<(PhotoAnalysis, bool)> {
        ensure!(base.is_none() || scope == AnalysisScope::Full, "unexpected Base seed");
        let catalog = crate::model_paths::ModelCatalogSnapshot::capture()?;
        catalog.validate_analysis(scope)?;
        let _catalog = catalog.enter();
        let decoded = input.decoded;
        if input.proxy.is_none() {
            input.proxy = Some(analysis_proxy(decoded)?);
        }
        let proxy = input.proxy.as_ref().unwrap();
        let (width, height) = proxy.dimensions();
        let proxy_dims = (width, height);
        let transform = ProxyTransform::new(decoded.width, decoded.height, width, height);
        let mut ports = Ports {
            proxy: OnceLock::from(proxy),
            ..Ports::default()
        };
        let mut ready = vec!["proxy"];
        let mut targets = Vec::new();

        // A failed round trip discards the entire seed; never mix two pose assignments.
        let mut upgrade_skip_reason: Option<&'static str> = None;
        let upgrade = base.and_then(|base| {
            if base.context.model != MODEL_REVISION {
                upgrade_skip_reason = Some("model_revision_mismatch");
                return None;
            }
            if (base.source_width, base.source_height) != (decoded.width, decoded.height) {
                upgrade_skip_reason = Some("source_dimensions_mismatch");
                return None;
            }
            if (base.proxy_width, base.proxy_height) != (width, height) {
                upgrade_skip_reason = Some("proxy_dimensions_mismatch");
                return None;
            }
            if width <= 1 || height <= 1 {
                upgrade_skip_reason = Some("proxy_too_small");
                return None;
            }
            if base.local_tone_bank.is_some() && base.bank().is_none()
            {
                upgrade_skip_reason = Some("bank_length_mismatch");
                return None;
            }
            let expected_hat = (width as usize).checked_mul(height as usize);
            if base
                .hat_mask
                .as_ref()
                .is_some_and(|hat| Some(hat.len()) != expected_hat)
            {
                upgrade_skip_reason = Some("hat_mask_length_mismatch");
                return None;
            }
            let Some(poses) = base
                .context
                .poses
                .iter()
                .map(|pose| transform.pose_to_proxy_exact(pose))
                .collect::<Option<Vec<_>>>()
            else {
                upgrade_skip_reason = Some("pose_roundtrip_inexact");
                return None;
            };
            let faces: Vec<_> = base
                .context
                .faces
                .iter()
                .map(|face| transform.face_to_proxy(face))
                .collect();
            ports.people = OnceLock::from(People { faces, poses });
            ports.bank = OnceLock::from(Bank {
                pixels: base.local_tone_bank.as_deref().map(Cow::Borrowed),
                hat_mask: base.hat_mask.as_deref().map(Cow::Borrowed),
                fine_masks: base.fine_masks.clone(),
                slots: base.slot_faces(),
            });
            ready.extend(["people", "bank"]);
            Some(base)
        });
        if base.is_some() {
            trace::event("analysis_upgrade", || {
                serde_json::json!({
                    "reused": upgrade.is_some(),
                    "reason": upgrade_skip_reason,
                    "faces": base.map(|b| b.context.faces.len()),
                    "poses": base.map(|b| b.context.poses.len()),
                })
            });
        }
        if upgrade.is_none() {
            targets.extend([
                "people",
                "bank",
                "faces",
                "smooth_flows",
                "previews",
            ]);
        }
        if scope.includes_body_shaping() {
            targets.push("materials");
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
        // Keep logits request-local. The bank consumes them only on a cache miss.
        let frame = std::sync::Mutex::new(None);
        let nodes = vec![
            node!(detected(proxy) => self.cached_node(
                "detected",
                "scrfd-grid0-shared-ranking-v5-darkboost",
                &[AnalysisModelKind::Scrfd],
                &[],
                proxy_dims,
                &catalog,
                |p| match p { NodePayload::Faces(v) => Some(v), _ => None },
                NodePayload::Faces,
                || with_model!(self, Scrfd, |model| model.detect(proxy))?
                    .context("required SCRFD model unavailable"),
            )),
            node!(conditions(proxy, people) => {
                let detected = &people.faces;
                let up = [digest_faces(detected)];
                self.cached_node(
                    "conditions",
                    crate::body_condition_v1::INPUT_VERSION,
                    &[AnalysisModelKind::BodyCondition],
                    &up,
                    proxy_dims,
                    &catalog,
                    |p| match p { NodePayload::Conditions(v) => Some(v), _ => None },
                    NodePayload::Conditions,
                    || self.infer_body_conditions(proxy, detected),
                )
            }),
            node!(person_boxes(proxy) => self.cached_node(
                "person_boxes",
                "dfine-s-obj2coco-rgb-linear-040-v2",
                &[AnalysisModelKind::PersonDetector],
                &[],
                proxy_dims,
                &catalog,
                |p| match p { NodePayload::PersonBoxes(v) => Some(v), _ => None },
                NodePayload::PersonBoxes,
                || with_model!(self, PersonDetector, |model| model.detect(proxy))?
                    .context("required person detector unavailable"),
            )),
            node!(primary_subjects(proxy, detected, person_boxes) => self.cached_node(
                "primary_subjects", "ranking-v7+person50-connected+head35-once+1to1-face-protect-v1",
                &[AnalysisModelKind::BodyParser, AnalysisModelKind::Scrfd],
                &[digest_faces(detected), digest_person_boxes(person_boxes)], proxy_dims, &catalog,
                |p| match p { NodePayload::Subjects(v) => Some(v), _ => None }, NodePayload::Subjects,
                || {
                    // Clean ownership requires an individual box prior, not a frame-wide prior.
                    let crop = with_model!(self, BodyParser, |model| {
                        if model.is_clean() { Ok(None) } else { model.parse_frame(proxy).map(Some) }
                    })?.flatten();
                    let selected = subjects::prepare(proxy, detected, person_boxes, crop.as_ref(), |bbox| {
                        with_model!(self, Scrfd, |model| model.detect_head(proxy, bbox))?
                            .context("required SCRFD unavailable during head rescue")
                    })?;
                    *frame.lock().unwrap() = crop;
                    Ok(selected)
                }
            )),
            node!(raw_poses(proxy, primary_subjects) => self.cached_node(
                "raw_poses",
                "rtmpose-m-body7-simcc-min4-v1",
                &[AnalysisModelKind::Pose],
                &[digest_person_boxes(&primary_subjects.bodies)],
                proxy_dims,
                &catalog,
                |p| match p { NodePayload::Poses(v) => Some(v), _ => None },
                NodePayload::Poses,
                || {
                    if primary_subjects.bodies.is_empty() { return Ok(Vec::new()); }
                    with_model!(self, Pose, |model| model.estimate_for_boxes(proxy, &primary_subjects.bodies))?
                        .context("required top-down pose model unavailable")
                },
            )),
            node!(people(proxy, primary_subjects, raw_poses) => {
                let up = [digest_people(&primary_subjects.faces, raw_poses), digest_person_boxes(&primary_subjects.bodies), [u8::from(primary_subjects.group); 32]];
                // Only a synthesized crop can trigger a landmark cross-check here.
                // Keep the other photographs' people nodes independent of the LM models.
                let verify_heads = raw_poses.len() > 1 && primary_subjects.bodies.iter().any(|b| {
                    b.source == crate::person_detector::DetectionSource::FaceSynthesis
                });
                let models: &[AnalysisModelKind] = if verify_heads {
                    &[AnalysisModelKind::Scrfd, AnalysisModelKind::Landmark142, AnalysisModelKind::LandmarkExt52]
                } else {
                    &[AnalysisModelKind::Scrfd]
                };
                let (faces, poses) = self.cached_node("people", "linked-prominence-v11-synthetic-head-check", models, &up, proxy_dims, &catalog,
                    |p| match p { NodePayload::People(f, p) => Some((f, p)), _ => None },
                    |(f, p)| NodePayload::People(f, p), || {
                        let (mut faces, mut poses) = (primary_subjects.faces.clone(), raw_poses.clone());
                        pose::associate_faces(&mut faces, &mut poses);
                        if crate::scrfd::has_pose_head_rescue_candidate(&poses, proxy.width(), proxy.height()) {
                            if let Some(rescued) = with_model!(self, Scrfd, |model| {
                                model.detect_pose_head_fallback(proxy, &poses, &faces)
                            })? {
                                if !rescued.is_empty() {
                                    faces.extend(rescued);
                                    crate::subject_ranking::rank_faces(&mut faces);
                                    pose::associate_faces(&mut faces, &mut poses);
                                }
                            }
                        }
                        if verify_heads {
                            pose::verify_synthetic_heads(&mut faces, &mut poses, &primary_subjects.bodies, |face| {
                                self.infer_cranial_landmarks(proxy, std::slice::from_ref(face))
                            })?;
                        }
                        pose::deduplicate_overlapping_poses(&mut faces, &mut poses);
                        subjects::order_faces_with_image(proxy, &mut faces, &mut poses, primary_subjects);
                        pose::filter_bystander_poses(&mut faces, &mut poses, proxy.width(), proxy.height());
                        pose::retain_primary_poses(&mut faces, &mut poses, pose::MAX_PERSONS);
                        Ok((faces, poses))
                    })?;
                Ok(People { faces, poses })
            }),
            node!(bank(proxy, people, primary_subjects) => {
                let up = [digest_people(&people.faces, &people.poses), digest_person_boxes(&primary_subjects.bodies), digest_person_boxes(&primary_subjects.garments)];
                let (pixels, hat_mask, fine_masks, slots) = self.cached_node(
                    "bank",
                    "body-parsing-v5-base+segnext22-protected+garment-roi-v6+topdown-rescue-v3+hat-mask-v1+fine-roi-v1+owners50-roi1+clean30-bilinear-v1+neck-ext-v3-arm-guard+multiperson-geodesic-v4-512px-ratio-gate+aux-eyelash-skin-excl-v1+fine-body-hair-owner-v1+aux-beard-roi-v1",
                    &[AnalysisModelKind::BodyParser, AnalysisModelKind::FaceParser],
                    &up,
                    proxy_dims,
                    &catalog,
                    |p| match p {
                        NodePayload::Bank { pixels, hat_mask, fine_masks, slots } => Some((pixels, hat_mask, fine_masks, slots)),
                        _ => None,
                    },
                    |(pixels, hat_mask, fine_masks, slots)| NodePayload::Bank { pixels, hat_mask, fine_masks, slots },
                    || self.parse_bank(proxy, &people.faces, &people.poses, primary_subjects, frame.lock().unwrap().take()),
                )?;
                Ok(Bank {
                    pixels: pixels.map(Cow::Owned),
                    hat_mask: hat_mask.map(Cow::Owned),
                    fine_masks,
                    slots,
                })
            }),
            node!(cranial(proxy, people) => {
                let detected = &people.faces;
                let up = [digest_faces(detected)];
                self.cached_node(
                    "cranial",
                    "lm194-ext52-vis142-proj106-regions-v3",
                    &[AnalysisModelKind::Landmark142, AnalysisModelKind::LandmarkExt52],
                    &up,
                    proxy_dims,
                    &catalog,
                    |p| match p { NodePayload::Faces(v) => Some(v), _ => None },
                    NodePayload::Faces,
                    || self.infer_cranial_landmarks(proxy, detected),
                )
            }),
            node!(faces(people, cranial) => {
                // Merge by ranked face index before alignment, keeping the association's person_id.
                ensure!(people.faces.len() == cranial.len(), "analysis face index mismatch");
                let mut faces = people.faces.clone();
                for (face, head) in faces.iter_mut().zip(cranial) {
                    face.landmarks.clone_from(&head.landmarks);
                    face.regions.clone_from(&head.regions);
                    face.landmarks_194.clone_from(&head.landmarks_194);
                    face.visibility_142.clone_from(&head.visibility_142);
                    face.pose_euler.clone_from(&head.pose_euler);
                }
                Ok(faces)
            }),
            node!(smooth_flows(proxy, faces, bank) => {
                let up = [digest_faces(faces), digest_bank(bank.pixels.as_deref(), bank.slots)];
                self.cached_node(
                    "smooth_flows",
                    "face-fluency-flow-v2+fluency-hair-excl-v1",
                    &[AnalysisModelKind::FaceSmoothFlow],
                    &up,
                    proxy_dims,
                    &catalog,
                    |p| match p { NodePayload::Flows(v) => Some(v), _ => None },
                    NodePayload::Flows,
                    || self.infer_face_smooth_flows(proxy, faces, bank.pixels.as_deref(), &bank.fine_masks, bank.slots),
                )
            }),
            node!(materials(proxy, people, conditions) => {
                let up = [
                    digest_people(&people.faces, &people.poses),
                    digest_conditions(conditions),
                ];
                self.cached_node(
                    "materials",
                    "body-shaping-v1+local-v1+scene-rgb8-v1",
                    &[AnalysisModelKind::BodyShaping, AnalysisModelKind::BodyShapingLocal],
                    &up,
                    proxy_dims,
                    &catalog,
                    |p| match p { NodePayload::Materials(v) => Some(v), _ => None },
                    NodePayload::Materials,
                    || self.infer_body_shaping_materials(proxy, &people.poses, conditions),
                )
            }),
            node!(previews(proxy, faces, bank) => Ok(slot_previews(proxy, faces, bank.slots))),
        ];
        let parallel = scope == AnalysisScope::Base && self.provider.parallel_ready();
        schedule::execute(nodes, ready, &targets, parallel)?;

        let mut body_shaping_materials = if scope.includes_body_shaping() {
            ports
                .materials
                .into_inner()
                .context("missing body materials")?
        } else {
            Vec::new()
        };
        let mut people = ports
            .people
            .into_inner()
            .context("missing associated people")?;
        if let (Some(direct), Some(selected)) = (ports.person_boxes.get(), ports.primary_subjects.get()) {
            trace::event("subject_boxes", || {
                let source = |[l,t,r,b]: [f32;4]| [transform.source_x(l),transform.source_y(t),transform.source_x(r),transform.source_y(b)];
                let garments: Vec<_> = people.poses.iter().map(|p| selected.bodies.iter().position(|q| q.bbox == p.bbox)
                    .map(|i| source(selected.garments[i].bbox))).collect();
                json!({"direct_boxes":direct.iter().map(|p| source(p.bbox)).collect::<Vec<_>>(),
                    "garment_boxes":garments,"horizontal_group":selected.group,"primary_subjects":selected.bodies})
            });
        }
        let source_poses = if let Some(base) = upgrade {
            &base.context.poses
        } else {
            for pose in &mut people.poses {
                transform.pose_to_source(pose);
            }
            &people.poses
        };
        scale_body_shaping_materials(
            &mut body_shaping_materials,
            source_poses,
            transform,
            decoded.width,
            decoded.height,
        )?;
        body_shaping_materials::validate_materials(
            &body_shaping_materials,
            source_poses,
            decoded.width,
            decoded.height,
            width,
            height,
        )?;
        if let Some(base) = upgrade {
            return Ok((PhotoAnalysis {
                context: base.context.clone(),
                source_width: base.source_width,
                source_height: base.source_height,
                proxy_width: base.proxy_width,
                proxy_height: base.proxy_height,
                person_count: base.person_count,
                face_mask_rgba: base.face_mask_rgba.clone(),
                local_tone_bank: base.local_tone_bank.clone(),
                hat_mask: base.hat_mask.clone(),
                fine_masks: base.fine_masks.clone(),
                retouch_patches: base.retouch_patches.clone(),
                slot_faces: base.slot_faces,
                person_previews: base.person_previews.clone(),
                face_smooth_flows: base.face_smooth_flows.clone(),
                body_shaping_materials,
            }, true));
        }

        let mut faces = ports.faces.into_inner().context("missing merged faces")?;
        let face_roles = crate::person_role::classify_faces_optional(&self.models_dir, proxy, &faces);
        for face in &mut faces {
            transform.face_to_source(face);
        }
        crate::person_role::register_analysis_roles(decoded.width, decoded.height, &faces, face_roles);
        let mut face_smooth_flows = ports
            .smooth_flows
            .into_inner()
            .context("missing smooth flows")?;
        for flow in face_smooth_flows.iter_mut().flatten() {
            flow.scale_to_source(transform.scale_x, transform.scale_y);
        }
        let mut bank = ports.bank.into_inner().context("missing semantic bank")?;
        let person_count = faces.len() + people.poses.iter().filter(|p| p.face_index.is_none()).count();
        let mut previews = ports.previews.into_inner().context("missing previews")?;
        bank.fine_masks.extra_faces.copy_from_slice(&bank.slots[DENSE_SLOTS..]);
        bank.fine_masks.extra_previews.swap_with_slice(&mut previews[DENSE_SLOTS..]);
        Ok((PhotoAnalysis {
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
            person_count: person_count as u32,
            face_mask_rgba: None,
            local_tone_bank: bank.pixels.map(Cow::into_owned),
            hat_mask: bank.hat_mask.map(Cow::into_owned),
            fine_masks: bank.fine_masks,
            retouch_patches: Vec::new(),
            slot_faces: std::array::from_fn(|i| bank.slots[i]),
            person_previews: std::array::from_fn(|i| previews[i].take()),
            face_smooth_flows,
            body_shaping_materials,
        }, false))
    }

    fn cached_node<T: Clone>(
        &self,
        port: &'static str,
        producer_version: &'static str,
        models: &[AnalysisModelKind],
        upstream_digests: &[[u8; 32]],
        proxy_dims: (u32, u32),
        catalog: &crate::model_paths::ModelCatalogSnapshot,
        extract: impl FnOnce(NodePayload) -> Option<T>,
        wrap: impl FnOnce(T) -> NodePayload,
        compute: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let Some((cache, ctx)) = &self.node_cache else {
            return compute();
        };
        let key = AnalysisNodeCache::compute_key(
            port,
            producer_version,
            models,
            upstream_digests,
            proxy_dims,
            catalog,
            &self.models_dir,
            ctx,
        );
        if let Some(key) = key {
            if let Some(payload) = cache.get(port, key, proxy_dims, ctx) {
                if let Some(value) = extract(payload) {
                    return Ok(value);
                }
            }
        }
        let guard = NodeFallbackGuard::enter();
        let value = compute()?;
        if !guard.fell_back() {
            if let Some(key) = key {
                let after_key = AnalysisNodeCache::compute_key(
                    port,
                    producer_version,
                    models,
                    upstream_digests,
                    proxy_dims,
                    catalog,
                    &self.models_dir,
                    ctx,
                );
                if after_key == Some(key) {
                    cache.put(port, key, wrap(value.clone()), proxy_dims, ctx);
                }
            }
        }
        Ok(value)
    }
}
