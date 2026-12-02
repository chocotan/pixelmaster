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
    let mut existing_retired = Vec::new();
    if same_source {
        for record in previous {
            match record.state {
                InstanceState::Active => old_active.push(record.clone()),
                InstanceState::Retired { .. } => existing_retired.push(record.clone()),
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
        if existing_retired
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
    let mut assigned_ids = Vec::with_capacity(entities.len());
    let mut active_records = Vec::with_capacity(entities.len());
    for (index, entity) in entities.iter().enumerate() {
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
        assigned_ids.push(id);
        active_records.push(IdentityRecord {
            id,
            state: InstanceState::Active,
            observation: entity.observation.clone(),
        });
    }

    let mut retired_candidates = existing_retired
        .into_iter()
        .map(|record| (record, false))
        .collect::<Vec<_>>();
    for (index, mut record) in old_active.into_iter().enumerate() {
        if !reused_old.contains(&index) {
            record.state = InstanceState::Retired {
                reason: InstanceRetirementReason::NotDetected,
            };
            report.retired.push(record.id);
            retired_candidates.push((record, true));
        }
    }
    active_records.extend(retain_retired_records(retired_candidates));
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
    for (entity, id) in entities.iter().zip(assigned_ids) {
        if let Some(face_index) = entity.face_index {
            next.faces[face_index].instance_id = Some(id);
        }
        if let Some(pose_index) = entity.pose_index {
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

fn retain_retired_records(mut records: Vec<(IdentityRecord, bool)>) -> Vec<IdentityRecord> {
    records.sort_by_key(|(record, newly_retired)| {
        let reason_priority = match record.state {
            InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            } => 0,
            InstanceState::Retired {
                reason: InstanceRetirementReason::NotDetected,
            } => 1,
            InstanceState::Active => 2,
        };
        (reason_priority, !*newly_retired, record.id)
    });
    records.truncate(MAX_RETIRED_IDENTITY_RECORDS);
    records.into_iter().map(|(record, _)| record).collect()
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
mod tests {
    use super::*;

    struct SequenceGenerator {
        ids: Vec<InstanceId>,
        index: usize,
    }

    impl SequenceGenerator {
        fn new(values: &[u8]) -> Self {
            Self {
                ids: values
                    .iter()
                    .map(|value| InstanceId::from_bytes([*value; 16]).unwrap())
                    .collect(),
                index: 0,
            }
        }
    }

    impl IdGenerator for SequenceGenerator {
        fn next_id(&mut self) -> Result<InstanceId, String> {
            let id = self.ids.get(self.index).copied().ok_or("exhausted")?;
            self.index += 1;
            Ok(id)
        }
    }

    fn face(x: f32) -> Face {
        Face {
            bbox: [x, 10.0, x + 40.0, 50.0],
            score: 0.9,
            kps: [
                [x + 10.0, 20.0],
                [x + 30.0, 20.0],
                [x + 20.0, 30.0],
                [x + 13.0, 40.0],
                [x + 27.0, 40.0],
            ],
            landmarks: (0..106)
                .map(|index| [x + 5.0 + index as f32 * 0.2, 25.0])
                .collect(),
            skin_tone: [0.5; 3],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    fn pose(x: f32, reliability: f32, face_index: Option<usize>) -> PoseInstance {
        let mut keypoints = [[0.0; 3]; 17];
        for (index, point) in keypoints.iter_mut().enumerate() {
            *point = [x + 20.0, 10.0 + index as f32 * 3.0, reliability];
        }
        PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [x, 0.0, x + 50.0, 100.0],
            score: 0.9,
            keypoints,
            face_index,
            reliability,
        }
    }

    fn context(xs: &[f32]) -> AIContext {
        AIContext {
            faces: xs.iter().map(|x| face(*x)).collect(),
            poses: xs
                .iter()
                .enumerate()
                .map(|(index, x)| pose(*x, 0.95, Some(index)))
                .collect(),
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        }
    }

    fn reconcile(
        previous: Option<&AIContext>,
        next: &mut AIContext,
        ids: &[u8],
    ) -> AssignmentReport {
        let mut generator = SequenceGenerator::new(ids);
        reconcile_ledger(
            previous.and_then(|value| value.source_key.as_deref()),
            previous.map_or(&[], |value| value.identity_ledger.as_slice()),
            next,
            "source-a",
            &mut generator,
        )
        .unwrap()
    }

    fn active_ids(context: &AIContext) -> Vec<InstanceId> {
        context
            .faces
            .iter()
            .map(|face| face.instance_id.unwrap())
            .collect()
    }

    fn id(value: u8) -> InstanceId {
        InstanceId::from_bytes([value; 16]).unwrap()
    }

    fn face_pose_observation(face_x: f32, pose_x: f32) -> IdentityObservation {
        let face = face(face_x);
        let pose = pose(pose_x, 0.95, None);
        entity(Some(0), Some(0), Some(&face), Some(&pose)).observation
    }

    fn snapshot(context: &AIContext) -> serde_json::Value {
        serde_json::to_value(context).unwrap()
    }

    fn seed_stale_identity_state(context: &mut AIContext) {
        for face in &mut context.faces {
            face.instance_id = Some(id(90));
        }
        for pose in &mut context.poses {
            pose.instance_id = Some(id(91));
        }
        context.source_key = Some("stale-source".into());
        context.identity_ledger = vec![IdentityRecord {
            id: id(92),
            state: InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            },
            observation: face_pose_observation(900.0, 900.0),
        }];
    }

    #[test]
    fn reversed_detector_order_inherits_by_geometry() {
        let mut previous = context(&[0.0, 100.0]);
        reconcile(None, &mut previous, &[1, 2]);
        let expected = active_ids(&previous);
        let mut next = context(&[100.0, 0.0]);
        let report = reconcile(Some(&previous), &mut next, &[3, 4]);
        assert_eq!(active_ids(&next), vec![expected[1], expected[0]]);
        assert_eq!(report.reused.len(), 2);
        assert!(report.created.is_empty());
    }

    #[test]
    fn delete_middle_and_add_or_disappear_touch_only_corresponding_ids() {
        let mut previous = context(&[0.0, 100.0, 200.0]);
        reconcile(None, &mut previous, &[1, 2, 3]);
        let old = active_ids(&previous);
        let mut next = context(&[0.0, 200.0, 300.0]);
        let report = reconcile(Some(&previous), &mut next, &[4, 5]);
        assert_eq!(
            active_ids(&next)[..2],
            old[..1]
                .iter()
                .chain(old[2..].iter())
                .copied()
                .collect::<Vec<_>>()
        );
        assert_eq!(report.created.len(), 1);
        assert_eq!(report.retired, vec![old[1]]);
    }

    #[test]
    fn source_boundary_and_retired_records_never_inherit() {
        let mut previous = context(&[0.0]);
        reconcile(None, &mut previous, &[1]);
        let old = active_ids(&previous)[0];
        previous.identity_ledger[0].state = InstanceState::Retired {
            reason: InstanceRetirementReason::UserDeleted,
        };
        let mut next = context(&[0.0]);
        let report = reconcile(Some(&previous), &mut next, &[2]);
        assert_ne!(active_ids(&next)[0], old);
        assert_eq!(report.created.len(), 1);
        assert!(next.identity_ledger.iter().any(|record| {
            record.id == old
                && record.state
                    == InstanceState::Retired {
                        reason: InstanceRetirementReason::UserDeleted,
                    }
        }));

        previous.source_key = Some("different".into());
        let mut other = context(&[0.0]);
        let report = reconcile(Some(&previous), &mut other, &[3]);
        assert_eq!(report.created.len(), 1);
        assert!(report.reused.is_empty());
    }

    #[test]
    fn near_tied_similar_people_are_new_instead_of_cross_inherited() {
        let id1 = InstanceId::from_bytes([1; 16]).unwrap();
        let id2 = InstanceId::from_bytes([2; 16]).unwrap();
        let observation = entity(Some(0), None, Some(&face(20.0)), None).observation;
        let previous = vec![
            IdentityRecord {
                id: id1,
                state: InstanceState::Active,
                observation: observation.clone(),
            },
            IdentityRecord {
                id: id2,
                state: InstanceState::Active,
                observation,
            },
        ];
        let mut next = context(&[20.0, 20.0]);
        next.poses.clear();
        let mut generator = SequenceGenerator::new(&[3, 4]);
        let report = reconcile_ledger(
            Some("source-a"),
            &previous,
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(report.ambiguous.len(), 2);
        assert_eq!(report.created.len(), 2);
        assert_eq!(report.retired.len(), 2);
    }

    #[test]
    fn pose_only_has_strict_reliability_and_iou_gate() {
        let old_id = InstanceId::from_bytes([1; 16]).unwrap();
        let old_pose = pose(0.0, 0.90, None);
        let previous = vec![IdentityRecord {
            id: old_id,
            state: InstanceState::Active,
            observation: entity(None, Some(0), None, Some(&old_pose)).observation,
        }];
        for (x, reliability, should_reuse) in
            [(2.0, 0.90, true), (2.0, 0.84, false), (20.0, 0.90, false)]
        {
            let mut next = AIContext {
                faces: vec![],
                poses: vec![pose(x, reliability, None)],
                model: "fixture".into(),
                source_key: None,
                identity_ledger: vec![],
            };
            let mut generator = SequenceGenerator::new(&[2]);
            let report = reconcile_ledger(
                Some("source-a"),
                &previous,
                &mut next,
                "source-a",
                &mut generator,
            )
            .unwrap();
            assert_eq!(!report.reused.is_empty(), should_reuse);
        }
    }

    #[test]
    fn nan_and_degenerate_observations_have_no_edge() {
        let id = InstanceId::from_bytes([1; 16]).unwrap();
        let mut bad = face(0.0);
        bad.bbox[2] = bad.bbox[0];
        bad.kps[0][0] = f32::NAN;
        let previous = vec![IdentityRecord {
            id,
            state: InstanceState::Active,
            observation: entity(Some(0), None, Some(&bad), None).observation,
        }];
        let mut next = context(&[0.0]);
        next.poses.clear();
        let mut generator = SequenceGenerator::new(&[2]);
        let report = reconcile_ledger(
            Some("source-a"),
            &previous,
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert!(report.reused.is_empty());

        let mut bad_landmarks = face(0.0);
        bad_landmarks.landmarks[10][1] = f32::INFINITY;
        let valid = face(0.0);
        assert!(edge_cost(
            &entity(Some(0), None, Some(&bad_landmarks), None).observation,
            &entity(Some(0), None, Some(&valid), None).observation,
        )
        .is_none());
    }

    #[test]
    fn modality_mismatch_nonfinite_pose_and_duplicate_ledger_are_rejected() {
        let id = InstanceId::from_bytes([1; 16]).unwrap();
        let old_pose = pose(0.0, 0.95, None);
        let record = IdentityRecord {
            id,
            state: InstanceState::Active,
            observation: entity(None, Some(0), None, Some(&old_pose)).observation,
        };
        let mut face_only = context(&[0.0]);
        face_only.poses.clear();
        let mut generator = SequenceGenerator::new(&[2]);
        let report = reconcile_ledger(
            Some("source-a"),
            std::slice::from_ref(&record),
            &mut face_only,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert!(report.reused.is_empty());

        let mut bad_pose = pose(0.0, 0.95, None);
        bad_pose.keypoints[3][0] = f32::NAN;
        let mut next = AIContext {
            faces: vec![],
            poses: vec![bad_pose],
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        };
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            std::slice::from_ref(&record),
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert!(report.reused.is_empty());

        let mut duplicate_next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[4]);
        assert_eq!(
            reconcile_ledger(
                Some("source-a"),
                &[record.clone(), record],
                &mut duplicate_next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::DuplicateLedgerId(id))
        );
    }

    #[test]
    fn eight_by_eight_exact_assignment_is_bounded_and_order_invariant() {
        let xs = (0..8).map(|index| index as f32 * 80.0).collect::<Vec<_>>();
        let mut previous = context(&xs);
        reconcile(None, &mut previous, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let expected = active_ids(&previous);
        let mut reversed = xs.clone();
        reversed.reverse();
        let mut next = context(&reversed);
        let report = reconcile(Some(&previous), &mut next, &[9]);
        assert_eq!(report.reused.len(), 8);
        assert_eq!(
            active_ids(&next),
            expected.into_iter().rev().collect::<Vec<_>>()
        );
    }

    #[test]
    fn id_collision_retries_and_exhaustion_is_explicit() {
        let mut previous = context(&[0.0]);
        reconcile(None, &mut previous, &[1]);
        let mut next = context(&[200.0]);
        let mut retry = SequenceGenerator::new(&[1, 2]);
        let report = reconcile_ledger(
            Some("source-a"),
            &previous.identity_ledger,
            &mut next,
            "source-a",
            &mut retry,
        )
        .unwrap();
        assert_eq!(
            report.created,
            vec![InstanceId::from_bytes([2; 16]).unwrap()]
        );

        struct Collision(InstanceId);
        impl IdGenerator for Collision {
            fn next_id(&mut self) -> Result<InstanceId, String> {
                Ok(self.0)
            }
        }
        let mut collision = Collision(InstanceId::from_bytes([1; 16]).unwrap());
        let mut next = context(&[200.0]);
        assert_eq!(
            reconcile_ledger(
                Some("source-a"),
                &previous.identity_ledger,
                &mut next,
                "source-a",
                &mut collision
            ),
            Err(ReconcileError::IdCollisionExhausted)
        );
    }

    #[test]
    fn point_distance_is_rms_euclidean_not_mean_euclidean() {
        let left = [[0.0; 2]; 5];
        let mut right = left;
        right[0] = [3.0, 4.0];

        let distance = point_rms_distance(&left, &right).unwrap();
        assert!((distance - 5.0_f64.sqrt()).abs() < 1e-12, "{distance}");
        assert!((distance - 1.0).abs() > 1.0);
    }

    #[test]
    fn dense_distance_trims_squared_distances_before_rms() {
        let left = vec![[0.0, 0.0]; 10];
        let mut right = vec![[1.0, 0.0]; 10];
        right[8] = [3.0, 0.0];
        right[9] = [100.0, 0.0];

        let distance = trimmed_squared_rms_distance(&left, &right).unwrap();
        let expected = (17.0_f64 / 9.0).sqrt();
        assert!((distance - expected).abs() < 1e-12, "{distance}");
        assert!((distance - 11.0 / 9.0).abs() > 0.1);

        let dense = vec![[0.0, 0.0]; 100];
        assert_eq!(dense_landmark_rms_distance(&dense, &dense), Some(0.0));
        assert_eq!(dense_landmark_rms_distance(&dense, &dense[..99]), None);
        let mut invalid_dense = dense.clone();
        invalid_dense[0][0] = f32::NAN;
        assert_eq!(dense_landmark_rms_distance(&dense, &invalid_dense), None);
    }

    #[test]
    fn face_cost_uses_distinct_dense_and_no_dense_formulas() {
        let with_dense = face_cost(0.50, 0.09, Some(0.03));
        let without_dense = face_cost(0.50, 0.09, None);
        assert!((with_dense - 0.425).abs() < 1e-12, "{with_dense}");
        assert!((without_dense - 0.50).abs() < 1e-12, "{without_dense}");

        let missing_dense_audit_cost = face_cost(0.25, 0.0, None);
        assert!((missing_dense_audit_cost - 0.45).abs() < 1e-12);
        assert_eq!(bounded_inherit_cost(missing_dense_audit_cost), None);
    }

    #[test]
    fn face_geometry_gates_and_missing_dense_audit_case_are_enforced() {
        let old_face = face(0.0);
        let old = entity(Some(0), None, Some(&old_face), None).observation;

        let mut missing_dense = old_face.clone();
        missing_dense.bbox = [24.0, 10.0, 64.0, 50.0];
        missing_dense.kps = old_face.kps;
        missing_dense.landmarks.clear();
        assert_eq!(bbox_iou(old_face.bbox, missing_dense.bbox), Some(0.25));
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&missing_dense), None).observation
        )
        .is_none());

        let mut d5_boundary = old_face.clone();
        for point in &mut d5_boundary.kps {
            point[0] += 7.2;
        }
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d5_boundary), None).observation
        )
        .is_some());
        d5_boundary.kps[0][0] += 0.2;
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d5_boundary), None).observation
        )
        .is_none());

        let mut d106_boundary = old_face.clone();
        for point in &mut d106_boundary.landmarks {
            point[0] += 4.8;
        }
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d106_boundary), None).observation
        )
        .is_some());
        for point in &mut d106_boundary.landmarks {
            point[0] += 0.01;
        }
        assert!(edge_cost(
            &old,
            &entity(Some(0), None, Some(&d106_boundary), None).observation
        )
        .is_none());
    }

    #[test]
    fn pose_policy_conflict_and_pose_only_boundaries_are_exact() {
        assert!(pose_conflicts(0.75, 0.099_999));
        assert!(!pose_conflicts(0.75, 0.10));
        assert!(!pose_conflicts(0.749_999, 0.0));

        let boundary_pose_cost = face_pose_cost(0.30, 0.10, 0.75);
        assert!((boundary_pose_cost - 0.39).abs() < 1e-12);
        assert_eq!(bounded_inherit_cost(boundary_pose_cost), None);

        let low_reliability_cost = face_pose_cost(0.0, 0.0, 0.50);
        assert!((low_reliability_cost - 0.10).abs() < 1e-12);
        let pose_only_boundary_cost = pose_only_cost(0.80);
        assert!((pose_only_boundary_cost - 0.20).abs() < 1e-12);
        assert_eq!(bounded_inherit_cost(pose_only_boundary_cost), Some(200_000));
    }

    #[test]
    fn different_source_ledger_is_still_validated_and_reserves_every_id() {
        let old_id = id(1);
        let record = IdentityRecord {
            id: old_id,
            state: InstanceState::Active,
            observation: face_pose_observation(0.0, 0.0),
        };
        let mut next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[1, 2]);
        let report = reconcile_ledger(
            Some("source-b"),
            std::slice::from_ref(&record),
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(report.created, vec![id(2)]);
        assert!(report.reused.is_empty());
        assert!(!next.identity_ledger.iter().any(|item| item.id == old_id));

        let mut duplicate_next = context(&[0.0]);
        let before = snapshot(&duplicate_next);
        let mut generator = SequenceGenerator::new(&[3]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &[record.clone(), record],
                &mut duplicate_next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::DuplicateLedgerId(old_id))
        );
        assert_eq!(snapshot(&duplicate_next), before);
    }

    #[test]
    fn every_error_path_leaves_next_completely_unchanged() {
        let mut too_many = context(
            &(0..=MAX_ENTITIES)
                .map(|index| index as f32 * 100.0)
                .collect::<Vec<_>>(),
        );
        seed_stale_identity_state(&mut too_many);
        let before = snapshot(&too_many);
        let mut generator = SequenceGenerator::new(&[1]);
        assert_eq!(
            reconcile_ledger(None, &[], &mut too_many, "source-a", &mut generator),
            Err(ReconcileError::TooManyEntities(MAX_ENTITIES + 1))
        );
        assert_eq!(snapshot(&too_many), before);

        // The first generated ID remains local when generating the second entity fails.
        let mut generator_error = context(&[0.0, 100.0]);
        seed_stale_identity_state(&mut generator_error);
        let before = snapshot(&generator_error);
        let mut generator = SequenceGenerator::new(&[1]);
        assert_eq!(
            reconcile_ledger(None, &[], &mut generator_error, "source-a", &mut generator,),
            Err(ReconcileError::IdGenerator("exhausted".into()))
        );
        assert_eq!(snapshot(&generator_error), before);

        struct Collision(InstanceId);
        impl IdGenerator for Collision {
            fn next_id(&mut self) -> Result<InstanceId, String> {
                Ok(self.0)
            }
        }
        let previous = vec![IdentityRecord {
            id: id(1),
            state: InstanceState::Active,
            observation: face_pose_observation(0.0, 0.0),
        }];
        let mut collision_error = context(&[200.0]);
        seed_stale_identity_state(&mut collision_error);
        let before = snapshot(&collision_error);
        let mut generator = Collision(id(1));
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &previous,
                &mut collision_error,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::IdCollisionExhausted)
        );
        assert_eq!(snapshot(&collision_error), before);
    }

    #[test]
    fn final_raw_cost_boundary_is_quantized_without_clamping() {
        assert_eq!(bounded_inherit_cost(0.320_000), Some(MAX_INHERIT_COST));
        assert_eq!(bounded_inherit_cost(0.320_001), None);
        assert_eq!(bounded_inherit_cost(0.402), None);
    }

    #[test]
    fn six_near_neighbor_pairs_inherit_exact_geometry_outside_margin() {
        let xs = (0..6)
            .flat_map(|pair| {
                let base = pair as f32 * 100.0;
                [base, base + 1.5]
            })
            .collect::<Vec<_>>();
        let mut previous = context(&xs);
        let first_ids = (1..=12).collect::<Vec<_>>();
        reconcile(None, &mut previous, &first_ids);
        let old_ids = active_ids(&previous).into_iter().collect::<HashSet<_>>();

        let swapped = xs
            .chunks_exact(2)
            .flat_map(|pair| [pair[1], pair[0]])
            .collect::<Vec<_>>();
        let mut next = context(&swapped);
        let report = reconcile(Some(&previous), &mut next, &[13]);

        assert_eq!(report.reused.len(), MAX_ENTITIES);
        assert!(report.created.is_empty());
        assert!(report.ambiguous.is_empty());
        assert!(report.retired.is_empty());
        assert!(active_ids(&next)
            .iter()
            .all(|instance_id| old_ids.contains(instance_id)));
    }

    #[test]
    fn user_deleted_tombstone_vetoes_nearby_active_inheritance() {
        let deleted = IdentityRecord {
            id: id(1),
            state: InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            },
            observation: face_pose_observation(0.0, 0.0),
        };
        let active = IdentityRecord {
            id: id(2),
            state: InstanceState::Active,
            observation: face_pose_observation(1.5, 1.5),
        };
        let new_observation = face_pose_observation(0.0, 0.0);
        assert!(edge_cost(&deleted.observation, &new_observation).is_some());
        assert!(edge_cost(&active.observation, &new_observation).is_some());

        let mut next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            &[deleted, active],
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(active_ids(&next), vec![id(3)]);
        assert_eq!(report.created, vec![id(3)]);
        assert_eq!(report.retired, vec![id(2)]);
        assert!(report.ambiguous.is_empty());
    }

    #[test]
    fn valid_pose_candidate_suppresses_face_only_competitor_but_has_fallback() {
        let face_only = IdentityRecord {
            id: id(1),
            state: InstanceState::Active,
            observation: {
                let face = face(0.0);
                entity(Some(0), None, Some(&face), None).observation
            },
        };
        let pose_aware = IdentityRecord {
            id: id(2),
            state: InstanceState::Active,
            observation: face_pose_observation(1.5, 0.0),
        };
        let new_observation = face_pose_observation(0.0, 0.0);
        assert!(
            edge_cost(&face_only.observation, &new_observation)
                < edge_cost(&pose_aware.observation, &new_observation)
        );

        let mut next = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            &[face_only.clone(), pose_aware],
            &mut next,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(active_ids(&next), vec![id(2)]);
        assert_eq!(report.reused, vec![id(2)]);

        let invalid_pose_candidate = IdentityRecord {
            id: id(2),
            state: InstanceState::Active,
            observation: face_pose_observation(1.5, 200.0),
        };
        assert!(edge_cost(&invalid_pose_candidate.observation, &new_observation).is_none());
        let mut fallback = context(&[0.0]);
        let mut generator = SequenceGenerator::new(&[3]);
        let report = reconcile_ledger(
            Some("source-a"),
            &[face_only, invalid_pose_candidate],
            &mut fallback,
            "source-a",
            &mut generator,
        )
        .unwrap();
        assert_eq!(active_ids(&fallback), vec![id(1)]);
        assert_eq!(report.reused, vec![id(1)]);
    }

    #[test]
    fn ledger_is_bounded_across_rounds_and_preserves_user_deleted_first() {
        let xs = (0..MAX_ENTITIES)
            .map(|index| index as f32 * 100.0)
            .collect::<Vec<_>>();
        let mut previous = context(&xs);
        reconcile(None, &mut previous, &(1..=12).collect::<Vec<_>>());
        let mut user_deleted_id = None;

        for round in 1..=8 {
            let shifted = xs
                .iter()
                .map(|x| x + round as f32 * 2_000.0)
                .collect::<Vec<_>>();
            let mut next = context(&shifted);
            let first_id = 1 + round * MAX_ENTITIES;
            let generated = (first_id..first_id + MAX_ENTITIES)
                .map(|value| value as u8)
                .collect::<Vec<_>>();
            let report = reconcile(Some(&previous), &mut next, &generated);
            assert_eq!(report.retired.len(), MAX_ENTITIES);
            let active_count = next
                .identity_ledger
                .iter()
                .filter(|record| record.state == InstanceState::Active)
                .count();
            let retired_count = next.identity_ledger.len() - active_count;
            assert_eq!(active_count, MAX_ACTIVE_IDENTITY_RECORDS);
            assert_eq!(
                retired_count,
                (round * MAX_ENTITIES).min(MAX_RETIRED_IDENTITY_RECORDS)
            );
            assert!(next.identity_ledger.len() <= MAX_IDENTITY_LEDGER_RECORDS);

            if round == 5 {
                let record = next
                    .identity_ledger
                    .iter_mut()
                    .find(|record| matches!(record.state, InstanceState::Retired { .. }))
                    .unwrap();
                record.state = InstanceState::Retired {
                    reason: InstanceRetirementReason::UserDeleted,
                };
                user_deleted_id = Some(record.id);
            }
            previous = next;
        }

        let user_deleted_id = user_deleted_id.unwrap();
        assert!(previous.identity_ledger.iter().any(|record| {
            record.id == user_deleted_id
                && record.state
                    == InstanceState::Retired {
                        reason: InstanceRetirementReason::UserDeleted,
                    }
        }));
    }

    #[test]
    fn oversized_ledgers_are_explicit_errors_without_mutating_next() {
        let observation = face_pose_observation(0.0, 0.0);
        let records = |count: usize, state: InstanceState| {
            (1..=count)
                .map(|value| IdentityRecord {
                    id: id(value as u8),
                    state,
                    observation: observation.clone(),
                })
                .collect::<Vec<_>>()
        };

        let mut next = context(&[0.0]);
        seed_stale_identity_state(&mut next);
        let before = snapshot(&next);
        let retired = records(
            MAX_RETIRED_IDENTITY_RECORDS + 1,
            InstanceState::Retired {
                reason: InstanceRetirementReason::NotDetected,
            },
        );
        let mut generator = SequenceGenerator::new(&[80]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &retired,
                &mut next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::TooManyRetiredRecords(
                MAX_RETIRED_IDENTITY_RECORDS + 1
            ))
        );
        assert_eq!(snapshot(&next), before);

        let active = records(MAX_ACTIVE_IDENTITY_RECORDS + 1, InstanceState::Active);
        let mut generator = SequenceGenerator::new(&[80]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &active,
                &mut next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::TooManyActiveRecords(
                MAX_ACTIVE_IDENTITY_RECORDS + 1
            ))
        );
        assert_eq!(snapshot(&next), before);

        let total = records(
            MAX_IDENTITY_LEDGER_RECORDS + 1,
            InstanceState::Retired {
                reason: InstanceRetirementReason::NotDetected,
            },
        );
        let mut generator = SequenceGenerator::new(&[80]);
        assert_eq!(
            reconcile_ledger(
                Some("source-b"),
                &total,
                &mut next,
                "source-a",
                &mut generator,
            ),
            Err(ReconcileError::TooManyLedgerRecords(
                MAX_IDENTITY_LEDGER_RECORDS + 1
            ))
        );
        assert_eq!(snapshot(&next), before);
    }

    #[test]
    fn dense_twelve_by_twelve_near_cost_assignment_uses_u16_bound() {
        let costs = (0..MAX_ENTITIES)
            .map(|new_index| {
                (0..MAX_ENTITIES)
                    .map(|old_index| {
                        Some(100_000 + (new_index as i64 - old_index as i64).abs() * 1_000)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let assignment = solve_assignment(&costs, None);
        assert_eq!(assignment.cost, MAX_ENTITIES as i64 * 100_000);
        assert_eq!(
            assignment.assignment,
            (0..MAX_ENTITIES).map(Some).collect::<Vec<_>>()
        );
    }

    #[test]
    fn geometry_key_collision_does_not_swap_inherited_ids_when_input_is_permuted() {
        let common_face = face(0.0);
        let mut previous = AIContext {
            faces: vec![common_face.clone(), common_face.clone()],
            poses: vec![pose(0.0, 0.95, Some(0)), pose(32.0, 0.95, Some(1))],
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        };
        reconcile(None, &mut previous, &[1, 2]);
        let old = active_ids(&previous);

        let mut next = AIContext {
            faces: vec![common_face.clone(), common_face],
            poses: vec![pose(32.0, 0.95, Some(0)), pose(0.0, 0.95, Some(1))],
            model: "fixture".into(),
            source_key: None,
            identity_ledger: vec![],
        };
        let entities = build_entities(&next);
        assert_eq!(entities[0].key, entities[1].key);
        let report = reconcile(Some(&previous), &mut next, &[3, 4]);
        assert_eq!(report.reused.len(), 2);
        assert!(report.created.is_empty());
        assert_eq!(active_ids(&next), vec![old[1], old[0]]);
        assert_eq!(
            next.poses
                .iter()
                .map(|pose| pose.instance_id.unwrap())
                .collect::<Vec<_>>(),
            vec![old[1], old[0]]
        );
    }

    #[test]
    fn mark_user_deleted_is_narrow_and_transactional() {
        let mut next = context(&[0.0, 100.0]);
        reconcile(None, &mut next, &[1, 2]);
        let deleted = next.faces[0].instance_id.unwrap();
        let survivor = next.faces[1].instance_id.unwrap();
        let observation = next
            .identity_ledger
            .iter()
            .find(|record| record.id == deleted)
            .unwrap()
            .observation
            .clone();

        assert_eq!(mark_user_deleted(&mut next, deleted), Ok(true));
        let record = next
            .identity_ledger
            .iter()
            .find(|record| record.id == deleted)
            .unwrap();
        assert_eq!(
            record.state,
            InstanceState::Retired {
                reason: InstanceRetirementReason::UserDeleted,
            }
        );
        assert_eq!(record.observation, observation);
        assert_eq!(next.faces[0].instance_id, None);
        assert_eq!(next.poses[0].instance_id, None);
        assert_eq!(next.faces[1].instance_id, Some(survivor));
        assert_eq!(next.poses[1].instance_id, Some(survivor));
        assert_eq!(mark_user_deleted(&mut next, deleted), Ok(false));

        let mut invalid = context(&[0.0]);
        reconcile(None, &mut invalid, &[3]);
        let target = invalid.faces[0].instance_id.unwrap();
        invalid
            .identity_ledger
            .push(invalid.identity_ledger[0].clone());
        let before = snapshot(&invalid);
        assert_eq!(
            mark_user_deleted(&mut invalid, target),
            Err(ReconcileError::DuplicateLedgerId(target))
        );
        assert_eq!(snapshot(&invalid), before);
    }

    #[test]
    fn fixed_cost_and_margin_boundaries_are_inclusive() {
        assert_eq!(bounded_inherit_cost(0.320_000), Some(MAX_INHERIT_COST));
        assert_eq!(bounded_inherit_cost(0.320_001), None);
        let costs = vec![vec![Some(100_000), Some(100_000 + AMBIGUITY_MARGIN)]];
        let best = solve_assignment(&costs, None);
        let alternative = solve_assignment(&costs, Some((0, 0)));
        assert_eq!(alternative.cost - best.cost, AMBIGUITY_MARGIN);
        assert_eq!(ambiguous_assignments(&costs, &best), vec![false]);
    }
}
