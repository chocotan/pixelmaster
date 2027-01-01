//! Stable identity reconciliation within one content-identical photo.
//! This module intentionally uses geometry only; it is not cross-photo ReID.

use crate::{pose::PoseInstance, AIContext, Face};
use pm_domain::{InstanceId, InstanceRetirementReason, InstanceState};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;

pub const RECONCILE_POLICY_REVISION: &str = "geometry-bijection-v1";
pub const MAX_ACTIVE_IDENTITY_RECORDS: usize = 12;
pub const MAX_RETIRED_IDENTITY_RECORDS: usize = 64;
pub const MAX_IDENTITY_LEDGER_RECORDS: usize =
    MAX_ACTIVE_IDENTITY_RECORDS + MAX_RETIRED_IDENTITY_RECORDS;
const COST_SCALE: f64 = 1_000_000.0;
const NEW_ID_COST: i64 = 400_000;
const MAX_INHERIT_COST: i64 = 320_000;
const AMBIGUITY_MARGIN: i64 = 80_000;
const MAX_ENTITIES: usize = MAX_ACTIVE_IDENTITY_RECORDS;
const MAX_ID_ATTEMPTS: usize = 64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FaceIdentityObservation {
    pub bbox: [f32; 4],
    pub keypoints: [[f32; 2]; 5],
    #[serde(default)]
    pub landmarks: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoseIdentityObservation {
    pub bbox: [f32; 4],
    pub keypoints: [[f32; 3]; 17],
    pub reliability: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IdentityObservation {
    #[serde(default)]
    pub face: Option<FaceIdentityObservation>,
    #[serde(default)]
    pub pose: Option<PoseIdentityObservation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IdentityRecord {
    pub id: InstanceId,
    pub state: InstanceState,
    pub observation: IdentityObservation,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AssignmentReport {
    /// Existing active IDs inherited by this revision.
    pub reused: Vec<InstanceId>,
    /// IDs generated for this revision.
    pub created: Vec<InstanceId>,
    /// IDs transitioned from active to retired in this call. Existing retired IDs are omitted.
    pub retired: Vec<InstanceId>,
    /// Newly generated IDs whose possible inheritance was rejected as ambiguous.
    pub ambiguous: Vec<InstanceId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconcileError {
    TooManyEntities(usize),
    TooManyLedgerRecords(usize),
    TooManyActiveRecords(usize),
    TooManyRetiredRecords(usize),
    DuplicateLedgerId(InstanceId),
    IdGenerator(String),
    IdCollisionExhausted,
}

impl fmt::Display for ReconcileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyEntities(count) => write!(
                formatter,
                "identity entity count {count} exceeds {MAX_ENTITIES}"
            ),
            Self::TooManyLedgerRecords(count) => write!(
                formatter,
                "identity ledger count {count} exceeds {MAX_IDENTITY_LEDGER_RECORDS}"
            ),
            Self::TooManyActiveRecords(count) => write!(
                formatter,
                "active identity ledger count {count} exceeds {MAX_ACTIVE_IDENTITY_RECORDS}"
            ),
            Self::TooManyRetiredRecords(count) => write!(
                formatter,
                "retired identity ledger count {count} exceeds {MAX_RETIRED_IDENTITY_RECORDS}"
            ),
            Self::DuplicateLedgerId(id) => write!(formatter, "duplicate identity ledger id {id}"),
            Self::IdGenerator(message) => {
                write!(formatter, "instance id generator failed: {message}")
            }
            Self::IdCollisionExhausted => {
                formatter.write_str("instance id generator collision retry exhausted")
            }
        }
    }
}

impl std::error::Error for ReconcileError {}

pub trait IdGenerator {
    fn next_id(&mut self) -> Result<InstanceId, String>;
}

#[derive(Debug, Default)]
pub struct UuidV4Generator;

impl IdGenerator for UuidV4Generator {
    fn next_id(&mut self) -> Result<InstanceId, String> {
        Ok(InstanceId::new_v4())
    }
}

#[derive(Debug, Clone)]
struct Entity {
    face_index: Option<usize>,
    pose_index: Option<usize>,
    observation: IdentityObservation,
    key: Vec<i64>,
}

/// Production convenience wrapper. Previous geometry and ledger are used only when source keys
/// match exactly; missing keys deliberately create new identities.
pub fn reconcile_context(
    previous: Option<&AIContext>,
    next: &mut AIContext,
    source_key: &str,
) -> Result<AssignmentReport, ReconcileError> {
    let mut generator = UuidV4Generator;
    reconcile_ledger(
        previous.and_then(|context| context.source_key.as_deref()),
        previous.map_or(&[], |context| context.identity_ledger.as_slice()),
        next,
        source_key,
        &mut generator,
    )
}

/// Retire exactly one reconciled identity after an explicit user deletion. This does not run
/// geometry matching or alter unrelated records.
pub fn mark_user_deleted(context: &mut AIContext, id: InstanceId) -> Result<bool, ReconcileError> {
    validate_ledger(&context.identity_ledger)?;
    let Some(index) = context
        .identity_ledger
        .iter()
        .position(|record| record.id == id)
    else {
        return Ok(false);
    };
    if context.identity_ledger[index].state != InstanceState::Active {
        return Ok(false);
    }

    context.identity_ledger[index].state = InstanceState::Retired {
        reason: InstanceRetirementReason::UserDeleted,
    };
    for face in &mut context.faces {
        if face.instance_id == Some(id) {
            face.instance_id = None;
        }
    }
    for pose in &mut context.poses {
        if pose.instance_id == Some(id) {
            pose.instance_id = None;
        }
    }
    Ok(true)
}

/// Reconcile one photo revision. Retired records are never candidates and no identity crosses a
/// source key boundary.
pub fn reconcile_ledger<G: IdGenerator>(
    previous_source_key: Option<&str>,
    previous: &[IdentityRecord],
    next: &mut AIContext,
    source_key: &str,
    generator: &mut G,
) -> Result<AssignmentReport, ReconcileError> {
    // Validate every supplied ledger before applying the source boundary. Its IDs remain reserved
    // even when the observations cannot participate in reconciliation.
    let mut used_ids = validate_ledger(previous)?;
    let same_source = previous_source_key == Some(source_key);
    let mut entities = build_entities(next);
    if entities.len() > MAX_ENTITIES {
        return Err(ReconcileError::TooManyEntities(entities.len()));
    }
    entities.sort_by(|left, right| left.key.cmp(&right.key));

    let mut old_active = Vec::new();
    let mut retired = Vec::new();
    if same_source {
        for record in previous {
            match record.state {
                InstanceState::Active => old_active.push(record),
                InstanceState::Retired { .. } => retired.push(record),
            }
        }
    }
    old_active.sort_by_key(|record| record.id);

    let mut costs = entities
        .iter()
        .map(|entity| {
            old_active
                .iter()
                .map(|old| edge_cost(&old.observation, &entity.observation))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    for (entity, row) in entities.iter().zip(&mut costs) {
        // A valid pose-aware candidate is stronger evidence than a face-only coincidence. Keep
        // face-only fallback only when no pose-aware candidate survives the normal edge gates.
        let has_pose_candidate = entity.observation.pose.is_some()
            && old_active
                .iter()
                .zip(row.iter())
                .any(|(old, cost)| old.observation.pose.is_some() && cost.is_some());
        if has_pose_candidate {
            for (old, cost) in old_active.iter().zip(row.iter_mut()) {
                if old.observation.pose.is_none() {
                    *cost = None;
                }
            }
        }

        // Retired records are tombstones, never positive candidates. A geometrically valid
        // tombstone match vetoes inheritance from a nearby active record.
        if retired
            .iter()
            .any(|retired| edge_cost(&retired.observation, &entity.observation).is_some())
        {
            row.fill(None);
        }
    }

    let best = solve_assignment(&costs, None);
    let ambiguous = ambiguous_assignments(&costs, &best);

    let mut report = AssignmentReport::default();
    let mut reused_old = HashSet::new();
    let mut assignments = Vec::with_capacity(entities.len());
    let mut active_records = Vec::with_capacity(entities.len());
    for (index, entity) in entities.into_iter().enumerate() {
        let assigned_old = best.assignment[index].filter(|_| !ambiguous[index]);
        let id = if let Some(old_index) = assigned_old {
            let id = old_active[old_index].id;
            reused_old.insert(old_index);
            report.reused.push(id);
            id
        } else {
            let id = generate_unique_id(generator, &mut used_ids)?;
            report.created.push(id);
            if ambiguous[index] {
                report.ambiguous.push(id);
            }
            id
        };
        assignments.push((entity.face_index, entity.pose_index, id));
        active_records.push(IdentityRecord {
            id,
            state: InstanceState::Active,
            observation: entity.observation,
        });
    }

    for (index, record) in old_active.into_iter().enumerate() {
        if !reused_old.contains(&index) {
            report.retired.push(record.id);
            retired.push(record);
        }
    }
    active_records.extend(retain_retired_records(retired));
    active_records.sort_by_key(|record| record.id);
    report.reused.sort();
    report.created.sort();
    report.retired.sort();
    report.ambiguous.sort();
    let committed_source_key = source_key.to_owned();

    // Commit only after validation, assignment, every ID generation, and ledger construction have
    // succeeded. Every error path above leaves the caller's next context byte-for-byte unchanged.
    for face in &mut next.faces {
        face.instance_id = None;
    }
    for pose in &mut next.poses {
        pose.instance_id = None;
    }
    for (face_index, pose_index, id) in assignments {
        if let Some(face_index) = face_index {
            next.faces[face_index].instance_id = Some(id);
        }
        if let Some(pose_index) = pose_index {
            next.poses[pose_index].instance_id = Some(id);
        }
    }
    next.source_key = Some(committed_source_key);
    next.identity_ledger = active_records;
    Ok(report)
}

fn validate_ledger(previous: &[IdentityRecord]) -> Result<HashSet<InstanceId>, ReconcileError> {
    if previous.len() > MAX_IDENTITY_LEDGER_RECORDS {
        return Err(ReconcileError::TooManyLedgerRecords(previous.len()));
    }

    let mut ids = HashSet::with_capacity(previous.len());
    let mut active_count = 0;
    let mut retired_count = 0;
    for record in previous {
        if !ids.insert(record.id) {
            return Err(ReconcileError::DuplicateLedgerId(record.id));
        }
        match record.state {
            InstanceState::Active => active_count += 1,
            InstanceState::Retired { .. } => retired_count += 1,
        }
    }
    if active_count > MAX_ACTIVE_IDENTITY_RECORDS {
        return Err(ReconcileError::TooManyActiveRecords(active_count));
    }
    if retired_count > MAX_RETIRED_IDENTITY_RECORDS {
        return Err(ReconcileError::TooManyRetiredRecords(retired_count));
    }
    Ok(ids)
}

fn ambiguous_assignments(costs: &[Vec<Option<i64>>], best: &Assignment) -> Vec<bool> {
    let mut ambiguous = vec![false; costs.len()];
    let old_count = costs.first().map_or(0, Vec::len);
    let mut old_owner = vec![None; old_count];
    for (new_index, old_index) in best.assignment.iter().enumerate() {
        if let Some(old_index) = old_index {
            old_owner[*old_index] = Some(new_index);
        }
    }

    for (new_index, old_index) in best.assignment.iter().enumerate() {
        let Some(old_index) = *old_index else {
            continue;
        };
        let chosen_cost = costs[new_index][old_index]
            .expect("an inherited assignment always has a valid edge cost");
        let threshold = chosen_cost + AMBIGUITY_MARGIN;

        let alternative = solve_assignment(costs, Some((new_index, old_index)));
        if alternative.cost - best.cost < AMBIGUITY_MARGIN {
            ambiguous[new_index] = true;
        }

        for (alternative_old, cost) in costs[new_index].iter().enumerate() {
            if alternative_old == old_index || cost.is_none_or(|cost| cost >= threshold) {
                continue;
            }
            ambiguous[new_index] = true;
            if let Some(other_new) = old_owner[alternative_old] {
                ambiguous[other_new] = true;
            }
        }

        for (alternative_new, row) in costs.iter().enumerate() {
            if alternative_new == new_index || row[old_index].is_none_or(|cost| cost >= threshold) {
                continue;
            }
            ambiguous[new_index] = true;
            ambiguous[alternative_new] = true;
        }
    }
    ambiguous
}

fn retain_retired_records(
    mut records: Vec<&IdentityRecord>,
) -> impl Iterator<Item = IdentityRecord> + '_ {
    // Previously active entries here are newly missed. Keep user deletions
    // first, then newly missed entries, then older misses. Clone only survivors.
    records.sort_by_key(|record| {
        let priority = match record.state {
            InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            } => 0,
            InstanceState::Active => 1,
            InstanceState::Retired {
                reason: InstanceRetirementReason::NotDetected,
            } => 2,
        };
        (priority, record.id)
    });
    records
        .into_iter()
        .take(MAX_RETIRED_IDENTITY_RECORDS)
        .cloned()
        .map(|mut retained| {
            if retained.state == InstanceState::Active {
                retained.state = InstanceState::Retired {
                    reason: InstanceRetirementReason::NotDetected,
                };
            }
            retained
        })
}

fn generate_unique_id<G: IdGenerator>(
    generator: &mut G,
    used: &mut HashSet<InstanceId>,
) -> Result<InstanceId, ReconcileError> {
    for _ in 0..MAX_ID_ATTEMPTS {
        let id = generator.next_id().map_err(ReconcileError::IdGenerator)?;
        if used.insert(id) {
            return Ok(id);
        }
    }
    Err(ReconcileError::IdCollisionExhausted)
}

fn build_entities(context: &AIContext) -> Vec<Entity> {
    let mut claimed_faces = HashSet::new();
    let mut entities = Vec::new();
    for (pose_index, pose) in context.poses.iter().enumerate() {
        let face_index = pose
            .face_index
            .filter(|index| *index < context.faces.len() && claimed_faces.insert(*index));
        entities.push(entity(
            face_index,
            Some(pose_index),
            face_index.map(|index| &context.faces[index]),
            Some(pose),
        ));
    }
    for (face_index, face) in context.faces.iter().enumerate() {
        if !claimed_faces.contains(&face_index) {
            entities.push(entity(Some(face_index), None, Some(face), None));
        }
    }
    entities
}

fn entity(
    face_index: Option<usize>,
    pose_index: Option<usize>,
    face: Option<&Face>,
    pose: Option<&PoseInstance>,
) -> Entity {
    let observation = IdentityObservation {
        face: face.map(|face| FaceIdentityObservation {
            bbox: face.bbox,
            keypoints: face.kps,
            landmarks: face.landmarks.clone(),
        }),
        pose: pose.map(|pose| PoseIdentityObservation {
            bbox: pose.bbox,
            keypoints: pose.keypoints,
            reliability: pose.reliability,
        }),
    };
    let key = geometry_key(&observation);
    Entity {
        face_index,
        pose_index,
        observation,
        key,
    }
}

fn geometry_key(observation: &IdentityObservation) -> Vec<i64> {
    let mut key = Vec::with_capacity(12);
    key.push(if observation.face.is_some() { 0 } else { 1 });
    if let Some(face) = &observation.face {
        key.extend(face.bbox.map(quantize_geometry));
        for point in face.keypoints {
            key.push(quantize_geometry(point[0]));
            key.push(quantize_geometry(point[1]));
        }
    } else if let Some(pose) = &observation.pose {
        key.extend(pose.bbox.map(quantize_geometry));
        key.push(quantize_geometry(pose.reliability));
    }
    key
}

fn quantize_geometry(value: f32) -> i64 {
    if value.is_finite() {
        (value as f64 * 1024.0).round() as i64
    } else {
        i64::MAX
    }
}

#[derive(Debug, Clone)]
struct Assignment {
    cost: i64,
    assignment: Vec<Option<usize>>,
}

fn solve_assignment(costs: &[Vec<Option<i64>>], forbidden: Option<(usize, usize)>) -> Assignment {
    fn solve(
        index: usize,
        mask: u16,
        costs: &[Vec<Option<i64>>],
        forbidden: Option<(usize, usize)>,
        memo: &mut HashMap<(usize, u16), Assignment>,
    ) -> Assignment {
        if index == costs.len() {
            return Assignment {
                cost: 0,
                assignment: Vec::new(),
            };
        }
        if let Some(cached) = memo.get(&(index, mask)) {
            return cached.clone();
        }
        let mut options = Vec::new();
        for old_index in 0..costs[index].len() {
            if mask & (1 << old_index) != 0 || forbidden == Some((index, old_index)) {
                continue;
            }
            if let Some(cost) = costs[index][old_index] {
                options.push((Some(old_index), cost, mask | (1 << old_index)));
            }
        }
        options.push((None, NEW_ID_COST, mask));
        let mut best: Option<Assignment> = None;
        for (choice, cost, next_mask) in options {
            let suffix = solve(index + 1, next_mask, costs, forbidden, memo);
            let mut assignment = Vec::with_capacity(suffix.assignment.len() + 1);
            assignment.push(choice);
            assignment.extend(suffix.assignment);
            let candidate = Assignment {
                cost: cost + suffix.cost,
                assignment,
            };
            let replace = best.as_ref().is_none_or(|current| {
                candidate.cost < current.cost
                    || (candidate.cost == current.cost
                        && assignment_key(&candidate.assignment)
                            < assignment_key(&current.assignment))
            });
            if replace {
                best = Some(candidate);
            }
        }
        let best = best.expect("new-id option always exists");
        memo.insert((index, mask), best.clone());
        best
    }
    solve(0, 0, costs, forbidden, &mut HashMap::new())
}

fn assignment_key(assignment: &[Option<usize>]) -> Vec<usize> {
    assignment
        .iter()
        .map(|value| value.unwrap_or(usize::MAX))
        .collect()
}

fn edge_cost(old: &IdentityObservation, new: &IdentityObservation) -> Option<i64> {
    if !valid_observation(old) || !valid_observation(new) {
        return None;
    }
    if let (Some(old_face), Some(new_face)) = (&old.face, &new.face) {
        let face_iou = bbox_iou(old_face.bbox, new_face.bbox)? as f64;
        let scale = observation_scale(old_face.bbox, new_face.bbox)? as f64;
        let d5 = point_rms_distance(&old_face.keypoints, &new_face.keypoints)? / scale;
        if quantized_metric(face_iou) < 250_000 || quantized_metric(d5) > 180_000 {
            return None;
        }

        let d106 = dense_landmark_rms_distance(&old_face.landmarks, &new_face.landmarks)
            .map(|distance| distance / scale);
        if d106.is_some_and(|distance| quantized_metric(distance) > 120_000) {
            return None;
        }

        let face_cost = face_cost(face_iou, d5, d106);
        let cost = if let (Some(old_pose), Some(new_pose)) = (&old.pose, &new.pose) {
            let reliability = old_pose.reliability.min(new_pose.reliability) as f64;
            let pose_iou = bbox_iou(old_pose.bbox, new_pose.bbox)? as f64;
            if pose_conflicts(reliability, pose_iou) {
                return None;
            }
            face_pose_cost(face_cost, pose_iou, reliability)
        } else {
            face_cost
        };
        return bounded_inherit_cost(cost);
    }

    let (Some(old_pose), Some(new_pose)) = (&old.pose, &new.pose) else {
        return None;
    };
    if quantized_metric(old_pose.reliability as f64) < 850_000
        || quantized_metric(new_pose.reliability as f64) < 850_000
    {
        return None;
    }
    let pose_iou = bbox_iou(old_pose.bbox, new_pose.bbox)? as f64;
    if quantized_metric(pose_iou) < 800_000 {
        return None;
    }
    bounded_inherit_cost(pose_only_cost(pose_iou))
}

fn face_cost(face_iou: f64, d5: f64, d106: Option<f64>) -> f64 {
    let e5 = d5 / 0.18;
    match d106 {
        Some(distance) => {
            let e106 = distance / 0.12;
            0.45 * (1.0 - face_iou) + 0.25 * e5 + 0.30 * e106
        }
        None => 0.60 * (1.0 - face_iou) + 0.40 * e5,
    }
}

fn pose_conflicts(reliability: f64, pose_iou: f64) -> bool {
    quantized_metric(reliability) >= 750_000 && quantized_metric(pose_iou) < 100_000
}

fn face_pose_cost(face_cost: f64, pose_iou: f64, reliability: f64) -> f64 {
    let pose_weight = 0.20 * reliability;
    (1.0 - pose_weight) * face_cost + pose_weight * (1.0 - pose_iou)
}

fn pose_only_cost(pose_iou: f64) -> f64 {
    1.0 - pose_iou
}

fn bounded_inherit_cost(cost: f64) -> Option<i64> {
    if !cost.is_finite() || cost < 0.0 {
        return None;
    }
    let quantized = quantized_metric(cost);
    (quantized <= MAX_INHERIT_COST).then_some(quantized)
}

fn quantized_metric(value: f64) -> i64 {
    (value * COST_SCALE).round() as i64
}

fn valid_observation(observation: &IdentityObservation) -> bool {
    let face_valid = observation.face.as_ref().is_none_or(|face| {
        valid_bbox(face.bbox)
            && face
                .keypoints
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            && face
                .landmarks
                .iter()
                .flatten()
                .all(|value| value.is_finite())
    });
    let pose_valid = observation.pose.as_ref().is_none_or(|pose| {
        valid_bbox(pose.bbox)
            && pose.reliability.is_finite()
            && (0.0..=1.0).contains(&pose.reliability)
            && pose
                .keypoints
                .iter()
                .flatten()
                .all(|value| value.is_finite())
    });
    face_valid && pose_valid && (observation.face.is_some() || observation.pose.is_some())
}

fn valid_bbox(bbox: [f32; 4]) -> bool {
    bbox.iter().all(|value| value.is_finite()) && bbox[2] > bbox[0] && bbox[3] > bbox[1]
}

fn bbox_iou(left: [f32; 4], right: [f32; 4]) -> Option<f32> {
    if !valid_bbox(left) || !valid_bbox(right) {
        return None;
    }
    let intersection = (left[2].min(right[2]) - left[0].max(right[0])).max(0.0)
        * (left[3].min(right[3]) - left[1].max(right[1])).max(0.0);
    let left_area = (left[2] - left[0]) * (left[3] - left[1]);
    let right_area = (right[2] - right[0]) * (right[3] - right[1]);
    let union = left_area + right_area - intersection;
    (union > 0.0).then_some(intersection / union)
}

fn observation_scale(left: [f32; 4], right: [f32; 4]) -> Option<f32> {
    if !valid_bbox(left) || !valid_bbox(right) {
        return None;
    }
    let left_area = (left[2] - left[0]) * (left[3] - left[1]);
    let right_area = (right[2] - right[0]) * (right[3] - right[1]);
    let scale = ((left_area.sqrt() + right_area.sqrt()) * 0.5).max(1.0);
    scale.is_finite().then_some(scale)
}

fn point_rms_distance<const N: usize>(left: &[[f32; 2]; N], right: &[[f32; 2]; N]) -> Option<f64> {
    if N == 0 {
        return None;
    }
    let mut squared_sum = 0.0;
    for (left, right) in left.iter().zip(right) {
        let dx = left[0] as f64 - right[0] as f64;
        let dy = left[1] as f64 - right[1] as f64;
        let squared_distance = dx * dx + dy * dy;
        if !squared_distance.is_finite() {
            return None;
        }
        squared_sum += squared_distance;
    }
    Some((squared_sum / N as f64).sqrt())
}

fn dense_landmark_rms_distance(left: &[[f32; 2]], right: &[[f32; 2]]) -> Option<f64> {
    if left.len() < 100 || left.len() != right.len() {
        return None;
    }
    trimmed_squared_rms_distance(left, right)
}

fn trimmed_squared_rms_distance(left: &[[f32; 2]], right: &[[f32; 2]]) -> Option<f64> {
    if left.is_empty() || left.len() != right.len() {
        return None;
    }
    let mut squared_distances = left
        .iter()
        .zip(right)
        .map(|(left, right)| {
            let dx = left[0] as f64 - right[0] as f64;
            let dy = left[1] as f64 - right[1] as f64;
            dx * dx + dy * dy
        })
        .collect::<Vec<_>>();
    if squared_distances.iter().any(|value| !value.is_finite()) {
        return None;
    }
    squared_distances.sort_by(f64::total_cmp);
    let keep = (squared_distances.len() * 9 / 10).max(1);
    let mean_squared = squared_distances[..keep].iter().sum::<f64>() / keep as f64;
    Some(mean_squared.sqrt())
}

#[cfg(test)]
mod tests;
