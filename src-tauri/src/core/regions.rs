use pm_domain::{
    CoordinateSpace, CoverageSummary, InstanceId, InstanceNode, InstanceRetirementReason,
    InstanceState, RegionExtent, RegionGraph, RegionId, RegionKind, RegionNode, RegionProvenance,
    RegionState,
};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

pub const REGION_CACHE_BUDGET_BYTES: usize = 128 * 1024 * 1024;
pub(crate) const LEGACY_RUNTIME_PRODUCER: &str = "legacy-runtime-masks";
pub(crate) const LEGACY_RUNTIME_REVISION: &str = "face-rgba-body-slots-v1";
const MAX_LEGACY_FACES: i32 = 8;

pub const LOCAL_TONE_CHANNELS: usize = pm_ai::body_parser::LOCAL_TONE_CHANNELS;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeMasks {
    /// Full decoded source extent used by SourcePixels region geometry.
    pub source_width: u32,
    pub source_height: u32,
    /// Proxy texture extent used for GPU upload and semantic-mask validation.
    pub width: u32,
    pub height: u32,
    pub face_rgba: Option<Vec<u8>>,
    pub face_state: RegionState,
    /// RGBA contains legacy all-skin union in R (mode=1) or four person slots (mode=2).
    pub body_rgba: Option<Vec<u8>>,
    pub body_state: RegionState,
    /// Person-major 4 x 5 semantic masks used by hierarchical local tone.
    pub local_tone_bank: Option<Vec<u8>>,
    pub local_tone_state: RegionState,
    pub body_mode: u8,
    pub body_slot_face_indices: [i32; 4],
}

impl RuntimeMasks {
    #[allow(clippy::too_many_arguments)]
    pub fn from_analysis(
        width: u32,
        height: u32,
        face_rgba: Option<Vec<u8>>,
        face_absent_state: RegionState,
        body_rgba: Option<Vec<u8>>,
        body_absent_state: RegionState,
        body_mode: u8,
        body_slot_face_indices: [i32; 4],
    ) -> Self {
        Self::from_analysis_with_source(
            width,
            height,
            width,
            height,
            face_rgba,
            face_absent_state,
            body_rgba,
            body_absent_state,
            body_mode,
            body_slot_face_indices,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_analysis_with_source(
        source_width: u32,
        source_height: u32,
        width: u32,
        height: u32,
        face_rgba: Option<Vec<u8>>,
        face_absent_state: RegionState,
        body_rgba: Option<Vec<u8>>,
        body_absent_state: RegionState,
        body_mode: u8,
        body_slot_face_indices: [i32; 4],
    ) -> Self {
        let local_tone_bank = body_rgba.as_deref().map(compatibility_local_tone_bank);
        Self::from_analysis_with_source_and_local(
            source_width,
            source_height,
            width,
            height,
            face_rgba,
            face_absent_state,
            body_rgba,
            body_absent_state.clone(),
            local_tone_bank,
            body_absent_state,
            body_mode,
            body_slot_face_indices,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_analysis_with_source_and_local(
        source_width: u32,
        source_height: u32,
        width: u32,
        height: u32,
        face_rgba: Option<Vec<u8>>,
        face_absent_state: RegionState,
        body_rgba: Option<Vec<u8>>,
        body_absent_state: RegionState,
        local_tone_bank: Option<Vec<u8>>,
        local_tone_absent_state: RegionState,
        body_mode: u8,
        body_slot_face_indices: [i32; 4],
    ) -> Self {
        let face_state = face_rgba
            .as_deref()
            .map(coverage_state)
            .unwrap_or(face_absent_state);
        let body_state = body_rgba
            .as_deref()
            .map(coverage_state)
            .unwrap_or(body_absent_state);
        let local_tone_state = local_tone_bank
            .as_deref()
            .map(coverage_state)
            .unwrap_or(local_tone_absent_state);
        Self {
            source_width,
            source_height,
            width,
            height,
            face_rgba,
            face_state,
            body_rgba,
            body_state,
            local_tone_bank,
            local_tone_state,
            body_mode,
            body_slot_face_indices,
        }
    }

    pub fn disabled() -> Self {
        Self {
            source_width: 1,
            source_height: 1,
            width: 1,
            height: 1,
            face_rgba: None,
            face_state: RegionState::Missing,
            body_rgba: None,
            body_state: RegionState::Missing,
            local_tone_bank: None,
            local_tone_state: RegionState::Missing,
            body_mode: 0,
            body_slot_face_indices: [-1; 4],
        }
    }

    pub fn byte_len(&self) -> usize {
        self.face_rgba.as_ref().map_or(0, Vec::len)
            + self.body_rgba.as_ref().map_or(0, Vec::len)
            + self.local_tone_bank.as_ref().map_or(0, Vec::len)
    }

    pub fn is_completed_cache_hit(&self) -> bool {
        self.face_state.is_completed_cache_hit()
            && self.body_state.is_completed_cache_hit()
            && self.local_tone_state.is_completed_cache_hit()
    }
}

fn compatibility_local_tone_bank(body_rgba: &[u8]) -> Vec<u8> {
    let mut bank = vec![0u8; body_rgba.len() / 4 * LOCAL_TONE_CHANNELS];
    for (pixel_index, pixel) in body_rgba.chunks_exact(4).enumerate() {
        for (slot, value) in pixel.iter().copied().enumerate() {
            let base =
                pixel_index * LOCAL_TONE_CHANNELS + slot * pm_ai::body_parser::LOCAL_TONE_SEMANTICS;
            bank[base + pm_ai::body_parser::LocalToneSemantic::WholePerson as usize] = value;
            bank[base + pm_ai::body_parser::LocalToneSemantic::AllSkin as usize] = value;
        }
    }
    bank
}

fn coverage_state(bytes: &[u8]) -> RegionState {
    RegionState::Ready {
        coverage: if bytes.iter().any(|value| *value != 0) {
            CoverageSummary::NonZero
        } else {
            CoverageSummary::Zero
        },
    }
}

#[derive(Debug)]
pub struct RuntimeRegionStore {
    entries: VecDeque<(String, RuntimeRegionSnapshot)>,
    budget_bytes: usize,
}

impl Default for RuntimeRegionStore {
    fn default() -> Self {
        Self::with_budget(REGION_CACHE_BUDGET_BYTES)
    }
}

impl RuntimeRegionStore {
    pub fn with_budget(budget_bytes: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            budget_bytes,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn get(&mut self, path: &str) -> Option<Arc<RuntimeMasks>> {
        self.promote(path, None).map(|snapshot| snapshot.masks)
    }

    pub fn get_for_source(
        &mut self,
        path: &str,
        source_key: &str,
    ) -> Option<RuntimeRegionSnapshot> {
        self.promote(path, Some(source_key))
    }

    fn promote(
        &mut self,
        path: &str,
        required_source_key: Option<&str>,
    ) -> Option<RuntimeRegionSnapshot> {
        let position = self.entries.iter().position(|(key, snapshot)| {
            key == path
                && required_source_key.map_or(true, |required| {
                    snapshot.source_key.as_deref() == Some(required)
                })
        })?;
        let entry = self.entries.remove(position)?;
        let snapshot = entry.1.clone();
        self.entries.push_back(entry);
        Some(snapshot)
    }

    pub fn insert(
        &mut self,
        path: String,
        masks: RuntimeMasks,
    ) -> Result<Arc<RuntimeMasks>, String> {
        let graph = describe_regions(&masks);
        self.hydrate(path, masks, graph)
            .map(|snapshot| snapshot.masks)
    }

    pub fn hydrate(
        &mut self,
        path: String,
        masks: RuntimeMasks,
        graph: RegionGraph,
    ) -> Result<RuntimeRegionSnapshot, String> {
        self.hydrate_persisted(path, None, masks, graph)
    }

    pub fn hydrate_persisted(
        &mut self,
        path: String,
        source_key: impl Into<Option<String>>,
        masks: RuntimeMasks,
        graph: RegionGraph,
    ) -> Result<RuntimeRegionSnapshot, String> {
        validate_runtime_masks(&masks)?;
        validate_region_graph(&graph, &masks)?;
        if let Some(position) = self.entries.iter().position(|(key, _)| key == &path) {
            self.entries.remove(position);
        }
        let snapshot = RuntimeRegionSnapshot {
            source_key: source_key.into(),
            masks: Arc::new(masks),
            graph: Arc::new(graph),
        };
        self.entries.push_back((path, snapshot.clone()));
        while self.entries.len() > 1 && self.total_bytes() > self.budget_bytes {
            self.entries.pop_front();
        }
        Ok(snapshot)
    }

    pub fn remap_deleted_face(
        &mut self,
        path: &str,
        deleted_face: usize,
        deleted_instance_id: Option<InstanceId>,
        current_context: Option<&pm_ai::AIContext>,
    ) -> Option<RuntimeRegionSnapshot> {
        let position = self.entries.iter().position(|(key, snapshot)| {
            if key != path {
                return false;
            }
            match (
                snapshot.source_key.as_deref(),
                current_context.and_then(|context| context.source_key.as_deref()),
            ) {
                (Some(stored), Some(current)) => stored == current,
                _ => true,
            }
        })?;
        let mut entry = self.entries.remove(position)?;

        if let Some(deleted_id) = deleted_instance_id {
            let graph = Arc::make_mut(&mut entry.1.graph);
            if let Some(context) = current_context {
                graph.schema_version = 2;
                graph.instances = identity_nodes(context);
            } else if let Some(instance) = graph
                .instances
                .iter_mut()
                .find(|instance| instance.id == deleted_id)
            {
                instance.state = InstanceState::Retired {
                    reason: InstanceRetirementReason::UserDeleted,
                };
            }
            graph.nodes.retain(|node| node.owner != Some(deleted_id));
            remove_dangling_parents(graph);

            let indices =
                compile_body_slot_face_indices(entry.1.masks.as_ref(), graph, current_context);
            Arc::make_mut(&mut entry.1.masks).body_slot_face_indices = indices;
        } else {
            let masks = Arc::make_mut(&mut entry.1.masks);
            for face_index in &mut masks.body_slot_face_indices {
                if *face_index == deleted_face as i32 {
                    *face_index = -1;
                } else if *face_index > deleted_face as i32 {
                    *face_index -= 1;
                }
            }
            let active_body_ids = masks
                .body_slot_face_indices
                .iter()
                .enumerate()
                .filter(|(_, face_index)| **face_index >= 0)
                .map(|(slot, _)| RegionId(20 + slot as u64))
                .collect::<HashSet<_>>();
            let graph = Arc::make_mut(&mut entry.1.graph);
            graph.nodes.retain(|node| {
                !(matches!(node.kind, RegionKind::BodySkin)
                    && (20..24).contains(&node.id.0)
                    && !active_body_ids.contains(&node.id))
            });
            remove_dangling_parents(graph);
        }

        debug_assert!(validate_runtime_masks(&entry.1.masks).is_ok());
        debug_assert!(validate_region_graph(&entry.1.graph, &entry.1.masks).is_ok());
        let updated = entry.1.clone();
        self.entries.push_back(entry);
        Some(updated)
    }

    pub fn snapshot(&mut self, path: &str) -> Option<RuntimeRegionSnapshot> {
        self.promote(path, None)
    }

    fn total_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|(_, snapshot)| snapshot.masks.byte_len())
            .sum()
    }

    #[cfg(test)]
    fn paths(&self) -> Vec<String> {
        self.entries.iter().map(|(path, _)| path.clone()).collect()
    }
}

#[derive(Debug, Clone)]
pub struct RuntimeRegionSnapshot {
    pub source_key: Option<String>,
    pub masks: Arc<RuntimeMasks>,
    pub graph: Arc<RegionGraph>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyTextureRole {
    FaceSemantic,
    BodyInstances,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyChannel {
    Red,
    Green,
    Blue,
    Alpha,
}

impl LegacyChannel {
    fn index(self) -> usize {
        match self {
            Self::Red => 0,
            Self::Green => 1,
            Self::Blue => 2,
            Self::Alpha => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyValuePredicate {
    NonZero,
    AtLeast(u8),
    Exact(u8),
}

impl LegacyValuePredicate {
    fn matches(self, value: u8) -> bool {
        match self {
            Self::NonZero => value != 0,
            Self::AtLeast(minimum) => value >= minimum,
            Self::Exact(expected) => value == expected,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyCoverageDecode {
    Normalized,
    Binary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacySampling {
    Linear,
    Nearest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyRegionScope {
    Global,
    BodySlot { slot: u8, legacy_face_index: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LegacyRegionBinding {
    pub region_id: RegionId,
    pub kind: RegionKind,
    pub texture_role: LegacyTextureRole,
    pub channel: LegacyChannel,
    pub predicate: LegacyValuePredicate,
    pub coverage_decode: LegacyCoverageDecode,
    pub sampling: LegacySampling,
    pub scope: LegacyRegionScope,
}

pub fn legacy_region_bindings(masks: &RuntimeMasks) -> Vec<LegacyRegionBinding> {
    let mut bindings = Vec::new();
    if masks.face_rgba.is_some() {
        bindings.extend([
            binding(
                1,
                RegionKind::FaceSkin,
                LegacyTextureRole::FaceSemantic,
                LegacyChannel::Red,
                LegacyValuePredicate::NonZero,
                LegacyCoverageDecode::Normalized,
                LegacySampling::Linear,
                LegacyRegionScope::Global,
            ),
            binding(
                2,
                RegionKind::Teeth,
                LegacyTextureRole::FaceSemantic,
                LegacyChannel::Green,
                LegacyValuePredicate::NonZero,
                LegacyCoverageDecode::Normalized,
                LegacySampling::Linear,
                LegacyRegionScope::Global,
            ),
            binding(
                3,
                RegionKind::Eyes,
                LegacyTextureRole::FaceSemantic,
                LegacyChannel::Blue,
                LegacyValuePredicate::NonZero,
                LegacyCoverageDecode::Normalized,
                LegacySampling::Linear,
                LegacyRegionScope::Global,
            ),
            binding(
                4,
                RegionKind::Lips,
                LegacyTextureRole::FaceSemantic,
                LegacyChannel::Alpha,
                LegacyValuePredicate::AtLeast(192),
                LegacyCoverageDecode::Normalized,
                LegacySampling::Linear,
                LegacyRegionScope::Global,
            ),
            binding(
                5,
                RegionKind::Hair,
                LegacyTextureRole::FaceSemantic,
                LegacyChannel::Alpha,
                LegacyValuePredicate::Exact(128),
                LegacyCoverageDecode::Binary,
                LegacySampling::Nearest,
                LegacyRegionScope::Global,
            ),
        ]);
    }
    match masks.body_mode {
        1 if masks.body_rgba.is_some() => bindings.push(binding(
            10,
            RegionKind::BodySkin,
            LegacyTextureRole::BodyInstances,
            LegacyChannel::Red,
            LegacyValuePredicate::NonZero,
            LegacyCoverageDecode::Normalized,
            LegacySampling::Linear,
            LegacyRegionScope::Global,
        )),
        2 if masks.body_rgba.is_some() => {
            for (slot, face_index) in masks.body_slot_face_indices.into_iter().enumerate() {
                if face_index < 0 {
                    continue;
                }
                bindings.push(binding(
                    20 + slot as u64,
                    RegionKind::BodySkin,
                    LegacyTextureRole::BodyInstances,
                    [
                        LegacyChannel::Red,
                        LegacyChannel::Green,
                        LegacyChannel::Blue,
                        LegacyChannel::Alpha,
                    ][slot],
                    LegacyValuePredicate::NonZero,
                    LegacyCoverageDecode::Normalized,
                    LegacySampling::Linear,
                    LegacyRegionScope::BodySlot {
                        slot: slot as u8,
                        legacy_face_index: face_index as u8,
                    },
                ));
            }
        }
        _ => {}
    }
    bindings
}

fn binding(
    id: u64,
    kind: RegionKind,
    texture_role: LegacyTextureRole,
    channel: LegacyChannel,
    predicate: LegacyValuePredicate,
    coverage_decode: LegacyCoverageDecode,
    sampling: LegacySampling,
    scope: LegacyRegionScope,
) -> LegacyRegionBinding {
    LegacyRegionBinding {
        region_id: RegionId(id),
        kind,
        texture_role,
        channel,
        predicate,
        coverage_decode,
        sampling,
        scope,
    }
}

pub fn describe_regions(masks: &RuntimeMasks) -> RegionGraph {
    describe_regions_with_context(masks, None)
}

pub fn describe_regions_with_context(
    masks: &RuntimeMasks,
    context: Option<&pm_ai::AIContext>,
) -> RegionGraph {
    let bindings = legacy_region_bindings(masks);
    let instances = context.map(identity_nodes).unwrap_or_default();
    let instance_ids = instances
        .iter()
        .map(|instance| instance.id)
        .collect::<HashSet<_>>();
    let mut nodes = Vec::with_capacity(bindings.len().max(2));
    for binding in bindings {
        let payload = match binding.texture_role {
            LegacyTextureRole::FaceSemantic => masks.face_rgba.as_deref(),
            LegacyTextureRole::BodyInstances => masks.body_rgba.as_deref(),
        };
        let state = payload
            .map(|bytes| binding_coverage_state(bytes, binding))
            .unwrap_or_else(|| match binding.texture_role {
                LegacyTextureRole::FaceSemantic => masks.face_state.clone(),
                LegacyTextureRole::BodyInstances => masks.body_state.clone(),
            });
        let mut node = region_node(binding.region_id, binding.kind, masks, state);
        if let LegacyRegionScope::BodySlot {
            legacy_face_index, ..
        } = binding.scope
        {
            node.owner = context
                .and_then(|context| context.faces.get(legacy_face_index as usize))
                .and_then(|face| face.instance_id)
                .filter(|owner| instance_ids.contains(owner));
        }
        nodes.push(node);
    }
    if masks.face_rgba.is_none() {
        nodes.push(region_node(
            RegionId(1),
            RegionKind::FaceSkin,
            masks,
            masks.face_state.clone(),
        ));
    }
    if masks.body_rgba.is_none() {
        nodes.push(region_node(
            RegionId(10),
            RegionKind::BodySkin,
            masks,
            masks.body_state.clone(),
        ));
    }
    RegionGraph {
        schema_version: if context.is_some() { 2 } else { 1 },
        instances,
        nodes,
    }
}

fn identity_nodes(context: &pm_ai::AIContext) -> Vec<InstanceNode> {
    let mut instances = context
        .identity_ledger
        .iter()
        .map(|record| InstanceNode {
            id: record.id,
            state: record.state,
        })
        .collect::<Vec<_>>();
    instances.sort_by_key(|instance| instance.id);
    instances
}

fn graph_is_identity_aware(graph: &RegionGraph) -> bool {
    graph.schema_version >= 2
        || !graph.instances.is_empty()
        || graph.nodes.iter().any(|node| node.owner.is_some())
}

pub(crate) fn identity_lineage_matches(graph: &RegionGraph, context: &pm_ai::AIContext) -> bool {
    if !graph_is_identity_aware(graph) {
        return false;
    }

    let graph_ids = graph
        .instances
        .iter()
        .map(|instance| instance.id)
        .collect::<HashSet<_>>();
    let context_ids = context
        .identity_ledger
        .iter()
        .map(|record| record.id)
        .collect::<HashSet<_>>();
    graph_ids.len() == graph.instances.len()
        && context_ids.len() == context.identity_ledger.len()
        && graph_ids == context_ids
}

pub(crate) fn overlay_region_identity(
    graph: &RegionGraph,
    context: &pm_ai::AIContext,
) -> RegionGraph {
    let mut overlaid = graph.clone();
    overlaid.schema_version = 2;
    overlaid.instances = identity_nodes(context);
    let active_ids = context
        .identity_ledger
        .iter()
        .filter(|record| record.state == InstanceState::Active)
        .map(|record| record.id)
        .collect::<HashSet<_>>();
    overlaid
        .nodes
        .retain(|node| node.owner.is_none_or(|owner| active_ids.contains(&owner)));
    remove_dangling_parents(&mut overlaid);
    overlaid
}

pub(crate) fn identity_context_is_complete(context: &pm_ai::AIContext, source_key: &str) -> bool {
    if context.source_key.as_deref() != Some(source_key) {
        return false;
    }

    let mut ledger_ids = HashSet::with_capacity(context.identity_ledger.len());
    let mut active_ids = HashSet::with_capacity(context.identity_ledger.len());
    for record in &context.identity_ledger {
        if !ledger_ids.insert(record.id) {
            return false;
        }
        if record.state == InstanceState::Active {
            active_ids.insert(record.id);
        }
    }

    let mut face_ids = HashSet::with_capacity(context.faces.len());
    for face in &context.faces {
        let Some(id) = face.instance_id else {
            return false;
        };
        if !face_ids.insert(id) || !active_ids.contains(&id) {
            return false;
        }
    }

    let mut pose_ids = HashSet::with_capacity(context.poses.len());
    let mut claimed_faces = HashSet::with_capacity(context.poses.len());
    let mut pose_only_ids = HashSet::with_capacity(context.poses.len());
    for pose in &context.poses {
        let Some(id) = pose.instance_id else {
            return false;
        };
        if !pose_ids.insert(id) || !active_ids.contains(&id) {
            return false;
        }
        match pose.face_index {
            Some(face_index) => {
                let Some(face) = context.faces.get(face_index) else {
                    return false;
                };
                if !claimed_faces.insert(face_index) || face.instance_id != Some(id) {
                    return false;
                }
            }
            None => {
                if face_ids.contains(&id) || !pose_only_ids.insert(id) {
                    return false;
                }
            }
        }
    }

    let referenced_ids = face_ids
        .union(&pose_only_ids)
        .copied()
        .collect::<HashSet<_>>();
    active_ids == referenced_ids
}

pub(crate) fn validate_region_identity(
    graph: &RegionGraph,
    masks: &RuntimeMasks,
    context: Option<&pm_ai::AIContext>,
    source_key: &str,
) -> Result<(), String> {
    let identity_graph = graph_is_identity_aware(graph);
    let Some(context) = context else {
        return if identity_graph {
            Err("identity-aware region graph requires AIContext".into())
        } else {
            Ok(())
        };
    };
    if context
        .source_key
        .as_deref()
        .is_some_and(|actual| actual != source_key)
    {
        return Err("AIContext source key does not match region source".into());
    }

    let complete = identity_context_is_complete(context, source_key);
    if !identity_graph && !complete {
        return Ok(());
    }
    if !complete {
        return Err("identity-aware region graph requires a complete AIContext".into());
    }
    if graph.instances.len() != context.identity_ledger.len()
        || context.identity_ledger.iter().any(|record| {
            !graph
                .instances
                .iter()
                .any(|instance| instance.id == record.id && instance.state == record.state)
        })
    {
        return Err("region graph instances do not match the identity ledger".into());
    }

    let active_ids = context
        .identity_ledger
        .iter()
        .filter(|record| record.state == InstanceState::Active)
        .map(|record| record.id)
        .collect::<HashSet<_>>();
    if graph
        .nodes
        .iter()
        .filter_map(|node| node.owner)
        .any(|owner| !active_ids.contains(&owner))
    {
        return Err("region graph owner is not an active identity".into());
    }
    if graph.nodes.iter().any(|node| {
        node.provenance.producer == LEGACY_RUNTIME_PRODUCER
            && !matches!(node.kind, RegionKind::BodySkin)
            && node.owner.is_some()
    }) {
        return Err("face-union regions cannot have an identity owner".into());
    }

    if masks.body_mode == 2 {
        for (slot, face_index) in masks.body_slot_face_indices.iter().copied().enumerate() {
            let slot_node = graph.nodes.iter().find(|node| {
                node.id == RegionId(20 + slot as u64) && matches!(node.kind, RegionKind::BodySkin)
            });
            if face_index < 0 {
                if slot_node.is_some_and(|node| node.owner.is_some()) {
                    return Err(format!("unused body slot {slot} has an identity owner"));
                }
                continue;
            }
            let face = context
                .faces
                .get(face_index as usize)
                .ok_or_else(|| format!("body slot {slot} references a missing face"))?;
            let expected_owner = face
                .instance_id
                .ok_or_else(|| format!("body slot {slot} references an unidentified face"))?;
            if slot_node.and_then(|node| node.owner) != Some(expected_owner) {
                return Err(format!(
                    "body slot {slot} owner does not match its referenced face"
                ));
            }
        }
    }
    Ok(())
}

pub fn compile_body_slot_face_indices(
    masks: &RuntimeMasks,
    graph: &RegionGraph,
    current_context: Option<&pm_ai::AIContext>,
) -> [i32; 4] {
    if masks.body_mode != 2 {
        return masks.body_slot_face_indices;
    }
    if graph.instances.is_empty() {
        return masks.body_slot_face_indices;
    }
    let Some(context) = current_context else {
        return [-1; 4];
    };
    let active_ids = context
        .identity_ledger
        .iter()
        .filter(|record| record.state == InstanceState::Active)
        .map(|record| record.id)
        .collect::<HashSet<_>>();
    let mut compiled = [-1; 4];
    for (slot, output) in compiled.iter_mut().enumerate() {
        let owner = graph
            .nodes
            .iter()
            .find(|node| {
                node.id == RegionId(20 + slot as u64) && matches!(node.kind, RegionKind::BodySkin)
            })
            .and_then(|node| node.owner);
        let Some(owner) = owner.filter(|owner| active_ids.contains(owner)) else {
            continue;
        };
        if let Some(index) = context
            .faces
            .iter()
            .take(MAX_LEGACY_FACES as usize)
            .position(|face| face.instance_id == Some(owner))
        {
            *output = index as i32;
        }
    }
    compiled
}

pub fn runtime_masks_for_context(
    masks: &RuntimeMasks,
    graph: &RegionGraph,
    current_context: Option<&pm_ai::AIContext>,
) -> RuntimeMasks {
    let mut adapted = masks.clone();
    adapted.body_slot_face_indices = compile_body_slot_face_indices(masks, graph, current_context);
    adapted
}

pub(crate) fn remove_dangling_parents(graph: &mut RegionGraph) {
    let retained = graph
        .nodes
        .iter()
        .map(|node| node.id)
        .collect::<HashSet<_>>();
    for node in &mut graph.nodes {
        node.parents.retain(|parent| retained.contains(parent));
    }
}

fn binding_coverage_state(bytes: &[u8], binding: LegacyRegionBinding) -> RegionState {
    let channel = binding.channel.index();
    let has_coverage = bytes
        .chunks_exact(4)
        .any(|pixel| binding.predicate.matches(pixel[channel]));
    RegionState::Ready {
        coverage: if has_coverage {
            CoverageSummary::NonZero
        } else {
            CoverageSummary::Zero
        },
    }
}

fn region_node(
    id: RegionId,
    kind: RegionKind,
    masks: &RuntimeMasks,
    state: RegionState,
) -> RegionNode {
    RegionNode {
        id,
        kind,
        coordinate_space: CoordinateSpace::SourcePixels,
        extent: RegionExtent {
            x: 0,
            y: 0,
            width: masks.source_width,
            height: masks.source_height,
        },
        provenance: RegionProvenance {
            producer: LEGACY_RUNTIME_PRODUCER.into(),
            revision: LEGACY_RUNTIME_REVISION.into(),
            schema_version: 1,
        },
        state,
        owner: None,
        parents: Vec::new(),
    }
}

pub trait LegacyRegionSink {
    fn set_face_semantic(&self, width: u32, height: u32, rgba: &[u8]);
    fn disable_face_semantic(&self);
    fn set_body_legacy(&self, width: u32, height: u32, mask: &[u8]);
    fn set_body_instances(&self, width: u32, height: u32, rgba: &[u8], slot_face_indices: [i32; 4]);
    fn disable_body(&self);
}

pub fn publish_runtime_masks(
    sink: &impl LegacyRegionSink,
    masks: &RuntimeMasks,
) -> Result<(), String> {
    validate_runtime_masks(masks)?;
    match masks.face_rgba.as_deref() {
        Some(face) => sink.set_face_semantic(masks.width, masks.height, face),
        None => sink.disable_face_semantic(),
    }
    match (masks.body_mode, masks.body_rgba.as_deref()) {
        (1, Some(body)) => {
            let union = body
                .chunks_exact(4)
                .map(|pixel| pixel[0])
                .collect::<Vec<_>>();
            sink.set_body_legacy(masks.width, masks.height, &union);
        }
        (2, Some(body)) => sink.set_body_instances(
            masks.width,
            masks.height,
            body,
            masks.body_slot_face_indices,
        ),
        _ => sink.disable_body(),
    }
    Ok(())
}

pub(crate) fn validate_region_graph(
    graph: &RegionGraph,
    masks: &RuntimeMasks,
) -> Result<(), String> {
    graph.validate().map_err(|error| error.to_string())?;
    for node in &graph.nodes {
        if node.extent.width == 0 || node.extent.height == 0 {
            return Err(format!("区域 {} 的 SourcePixels extent 为空", node.id.0));
        }
        let right = node
            .extent
            .x
            .checked_add(node.extent.width)
            .ok_or_else(|| format!("区域 {} 的 SourcePixels x extent 溢出", node.id.0))?;
        let bottom = node
            .extent
            .y
            .checked_add(node.extent.height)
            .ok_or_else(|| format!("区域 {} 的 SourcePixels y extent 溢出", node.id.0))?;
        if right > masks.source_width || bottom > masks.source_height {
            return Err(format!(
                "区域 {} 的 SourcePixels extent 超出源图边界",
                node.id.0
            ));
        }
    }
    Ok(())
}

pub fn validate_runtime_masks(masks: &RuntimeMasks) -> Result<(), String> {
    if masks.source_width == 0 || masks.source_height == 0 {
        return Err("源图区域尺寸必须大于零".into());
    }
    if masks.width > masks.source_width || masks.height > masks.source_height {
        return Err("区域纹理尺寸不能超过 SourcePixels extent".into());
    }
    if masks.width == 0 || masks.height == 0 {
        return Err("区域纹理尺寸必须大于零".into());
    }
    let pixel_count = masks
        .width
        .checked_mul(masks.height)
        .ok_or("区域纹理尺寸溢出")? as usize;
    let rgba_len = pixel_count.checked_mul(4).ok_or("区域纹理长度溢出")?;
    let local_tone_len = pixel_count
        .checked_mul(LOCAL_TONE_CHANNELS)
        .ok_or("局部影调语义 bank 长度溢出")?;

    match masks.face_rgba.as_deref() {
        Some(face) if face.len() != rgba_len => return Err("脸部区域 RGBA 长度不匹配".into()),
        Some(face) if !ready_coverage_matches(&masks.face_state, face) => {
            return Err("脸部区域 coverage 与 payload 不一致".into());
        }
        Some(_) if !matches!(masks.face_state, RegionState::Ready { .. }) => {
            return Err("脸部区域 payload 必须处于 Ready".into());
        }
        None if matches!(masks.face_state, RegionState::Ready { .. }) => {
            return Err("Ready 脸部区域缺少 payload".into());
        }
        _ => {}
    }

    match (masks.local_tone_bank.as_deref(), &masks.local_tone_state) {
        (Some(bank), RegionState::Ready { .. }) => {
            if bank.len() != local_tone_len {
                return Err("局部影调语义 bank 长度不匹配".into());
            }
            if !ready_coverage_matches(&masks.local_tone_state, bank) {
                return Err("局部影调语义 bank coverage 与 payload 不一致".into());
            }
        }
        (Some(_), _) => return Err("局部影调语义 bank payload 必须处于 Ready".into()),
        (None, RegionState::Ready { .. }) => {
            return Err("Ready 局部影调语义 bank 缺少 payload".into());
        }
        (None, _) => {}
    }

    match (masks.body_mode, masks.body_rgba.as_deref()) {
        (0, None) => {
            if matches!(masks.body_state, RegionState::Ready { .. }) {
                return Err("Ready 身体区域缺少 payload".into());
            }
            if masks.local_tone_bank.is_some()
                || matches!(masks.local_tone_state, RegionState::Ready { .. })
            {
                return Err("禁用身体区域不能保留局部影调语义 bank".into());
            }
            if masks.body_slot_face_indices != [-1; 4] {
                return Err("禁用身体区域不能保留人物 slot".into());
            }
        }
        (1, Some(body)) => {
            if masks.local_tone_bank.is_none() {
                return Err("legacy 身体区域缺少局部影调语义 bank".into());
            }
            if body.len() != rgba_len {
                return Err("legacy 身体区域 RGBA 长度不匹配".into());
            }
            if !ready_coverage_matches(&masks.body_state, body) {
                return Err("legacy 身体区域 coverage 与 payload 不一致".into());
            }
            if !matches!(masks.body_state, RegionState::Ready { .. }) {
                return Err("legacy 身体区域 payload 必须处于 Ready".into());
            }
            if masks.body_slot_face_indices != [-1; 4] {
                return Err("legacy 身体区域不能保留人物 slot".into());
            }
        }
        (2, Some(body)) => {
            if masks.local_tone_bank.is_none() {
                return Err("身体实例缺少局部影调语义 bank".into());
            }
            if body.len() != rgba_len {
                return Err("身体实例 RGBA 长度不匹配".into());
            }
            if !ready_coverage_matches(&masks.body_state, body) {
                return Err("身体实例 coverage 与 payload 不一致".into());
            }
            if !matches!(masks.body_state, RegionState::Ready { .. }) {
                return Err("身体实例 payload 必须处于 Ready".into());
            }
            if masks
                .body_slot_face_indices
                .iter()
                .any(|face| !(-1..MAX_LEGACY_FACES).contains(face))
            {
                return Err("身体实例 face slot 超出 -1..7".into());
            }
        }
        (0, Some(_)) => return Err("禁用身体区域不能携带 payload".into()),
        (1 | 2, None) => return Err("启用身体区域缺少 payload".into()),
        _ => return Err("body_mode 只能为 0、1 或 2".into()),
    }
    Ok(())
}

fn ready_coverage_matches(state: &RegionState, bytes: &[u8]) -> bool {
    match state {
        RegionState::Ready { coverage } => {
            *coverage
                == match bytes.iter().any(|value| *value != 0) {
                    true => CoverageSummary::NonZero,
                    false => CoverageSummary::Zero,
                }
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Call {
        Face(u32, u32, Vec<u8>),
        FaceDisabled,
        BodyLegacy(u32, u32, Vec<u8>),
        BodyInstances(u32, u32, Vec<u8>, [i32; 4]),
        BodyDisabled,
    }

    #[derive(Default)]
    struct RecordingSink {
        calls: RefCell<Vec<Call>>,
    }

    impl LegacyRegionSink for RecordingSink {
        fn set_face_semantic(&self, width: u32, height: u32, rgba: &[u8]) {
            self.calls
                .borrow_mut()
                .push(Call::Face(width, height, rgba.to_vec()));
        }

        fn disable_face_semantic(&self) {
            self.calls.borrow_mut().push(Call::FaceDisabled);
        }

        fn set_body_legacy(&self, width: u32, height: u32, mask: &[u8]) {
            self.calls
                .borrow_mut()
                .push(Call::BodyLegacy(width, height, mask.to_vec()));
        }

        fn set_body_instances(
            &self,
            width: u32,
            height: u32,
            rgba: &[u8],
            slot_face_indices: [i32; 4],
        ) {
            self.calls.borrow_mut().push(Call::BodyInstances(
                width,
                height,
                rgba.to_vec(),
                slot_face_indices,
            ));
        }

        fn disable_body(&self) {
            self.calls.borrow_mut().push(Call::BodyDisabled);
        }
    }

    fn masks(
        face: Option<Vec<u8>>,
        body: Option<Vec<u8>>,
        body_mode: u8,
        slots: [i32; 4],
    ) -> RuntimeMasks {
        RuntimeMasks::from_analysis(
            2,
            1,
            face,
            RegionState::Empty,
            body,
            RegionState::Empty,
            body_mode,
            slots,
        )
    }

    fn instance_id(value: u8) -> InstanceId {
        InstanceId::from_bytes([value; 16]).unwrap()
    }

    fn identity_context(ids: &[InstanceId]) -> pm_ai::AIContext {
        pm_ai::AIContext {
            faces: ids
                .iter()
                .map(|id| pm_ai::Face {
                    bbox: [0.0, 0.0, 10.0, 10.0],
                    score: 1.0,
                    kps: [[0.0; 2]; 5],
                    landmarks: Vec::new(),
                    skin_tone: [0.5; 3],
                    regions: None,
                    person_id: None,
                    instance_id: Some(*id),
                })
                .collect(),
            poses: Vec::new(),
            model: "identity-fixture".into(),
            source_key: Some("source-a".into()),
            identity_ledger: ids
                .iter()
                .map(|id| pm_ai::reconcile::IdentityRecord {
                    id: *id,
                    state: InstanceState::Active,
                    observation: pm_ai::reconcile::IdentityObservation {
                        face: None,
                        pose: None,
                    },
                })
                .collect(),
        }
    }

    fn pose(id: Option<InstanceId>, face_index: Option<usize>) -> pm_ai::pose::PoseInstance {
        pm_ai::pose::PoseInstance {
            person_id: 0,
            instance_id: id,
            bbox: [0.0, 0.0, 10.0, 20.0],
            score: 1.0,
            keypoints: [[0.0; 3]; 17],
            face_index,
            reliability: 1.0,
        }
    }

    #[test]
    fn identity_completeness_requires_a_strict_entity_ledger_bijection() {
        let first = instance_id(1);
        let second = instance_id(2);
        let mut valid = identity_context(&[first, second]);
        valid.poses = vec![pose(Some(first), Some(0)), pose(Some(second), Some(1))];
        assert!(identity_context_is_complete(&valid, "source-a"));

        let mut empty = identity_context(&[]);
        assert!(identity_context_is_complete(&empty, "source-a"));
        empty
            .identity_ledger
            .push(pm_ai::reconcile::IdentityRecord {
                id: first,
                state: InstanceState::Retired {
                    reason: InstanceRetirementReason::NotDetected,
                },
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            });
        assert!(identity_context_is_complete(&empty, "source-a"));

        let mut pose_only = identity_context(&[]);
        pose_only.poses.push(pose(Some(first), None));
        pose_only
            .identity_ledger
            .push(pm_ai::reconcile::IdentityRecord {
                id: first,
                state: InstanceState::Active,
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            });
        assert!(identity_context_is_complete(&pose_only, "source-a"));

        assert!(!identity_context_is_complete(&valid, "other-source"));

        let mut duplicate_ledger = valid.clone();
        duplicate_ledger
            .identity_ledger
            .push(duplicate_ledger.identity_ledger[0].clone());
        assert!(!identity_context_is_complete(&duplicate_ledger, "source-a"));

        let mut missing_face_id = valid.clone();
        missing_face_id.faces[0].instance_id = None;
        assert!(!identity_context_is_complete(&missing_face_id, "source-a"));

        let mut duplicate_face_id = valid.clone();
        duplicate_face_id.faces[1].instance_id = Some(first);
        assert!(!identity_context_is_complete(
            &duplicate_face_id,
            "source-a"
        ));

        let mut missing_pose_id = valid.clone();
        missing_pose_id.poses[0].instance_id = None;
        assert!(!identity_context_is_complete(&missing_pose_id, "source-a"));

        let mut invalid_face_index = valid.clone();
        invalid_face_index.poses[0].face_index = Some(9);
        assert!(!identity_context_is_complete(
            &invalid_face_index,
            "source-a"
        ));

        let mut mismatched_face = valid.clone();
        mismatched_face.poses[0].instance_id = Some(second);
        assert!(!identity_context_is_complete(&mismatched_face, "source-a"));

        let mut duplicate_face_claim = valid.clone();
        duplicate_face_claim.poses[1].face_index = Some(0);
        duplicate_face_claim.poses[1].instance_id = Some(first);
        assert!(!identity_context_is_complete(
            &duplicate_face_claim,
            "source-a"
        ));

        let mut unreferenced_active = valid.clone();
        unreferenced_active.faces.pop();
        unreferenced_active.poses.pop();
        assert!(!identity_context_is_complete(
            &unreferenced_active,
            "source-a"
        ));

        let mut retired_reference = valid;
        retired_reference.identity_ledger[0].state = InstanceState::Retired {
            reason: InstanceRetirementReason::UserDeleted,
        };
        assert!(!identity_context_is_complete(
            &retired_reference,
            "source-a"
        ));
    }

    #[test]
    fn graph_identity_validation_is_strict_but_legacy_incomplete_can_upgrade() {
        let first = instance_id(1);
        let second = instance_id(2);
        let context = identity_context(&[first, second]);
        let masks = masks(None, Some(vec![1; 8]), 2, [0, 1, -1, -1]);
        let graph = describe_regions_with_context(&masks, Some(&context));
        validate_region_identity(&graph, &masks, Some(&context), "source-a").unwrap();

        let mut wrong_state = graph.clone();
        wrong_state.instances[0].state = InstanceState::Retired {
            reason: InstanceRetirementReason::NotDetected,
        };
        assert!(
            validate_region_identity(&wrong_state, &masks, Some(&context), "source-a").is_err()
        );

        let mut wrong_slot_owner = graph.clone();
        wrong_slot_owner
            .nodes
            .iter_mut()
            .find(|node| node.id == RegionId(20))
            .unwrap()
            .owner = Some(second);
        assert!(
            validate_region_identity(&wrong_slot_owner, &masks, Some(&context), "source-a")
                .is_err()
        );

        let mut owned_face_union = graph.clone();
        owned_face_union
            .nodes
            .iter_mut()
            .find(|node| node.kind == RegionKind::FaceSkin)
            .unwrap()
            .owner = Some(first);
        assert!(
            validate_region_identity(&owned_face_union, &masks, Some(&context), "source-a")
                .is_err()
        );

        let legacy = describe_regions(&masks);
        let mut incomplete = identity_context(&[]);
        incomplete.source_key = None;
        incomplete.faces.push(pm_ai::Face {
            bbox: [0.0, 0.0, 10.0, 10.0],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            skin_tone: [0.5; 3],
            regions: None,
            person_id: None,
            instance_id: None,
        });
        validate_region_identity(&legacy, &masks, Some(&incomplete), "source-a").unwrap();

        let mut identity_graph = legacy;
        identity_graph.schema_version = 2;
        assert!(
            validate_region_identity(&identity_graph, &masks, Some(&incomplete), "source-a")
                .is_err()
        );
    }

    #[test]
    fn lineage_ignores_state_but_requires_an_identity_graph_and_exact_ids() {
        let first = instance_id(1);
        let second = instance_id(2);
        let context = identity_context(&[first, second]);
        let masks = masks(None, Some(vec![1; 8]), 2, [0, 1, -1, -1]);
        let graph = describe_regions_with_context(&masks, Some(&context));

        let mut state_override = context.clone();
        state_override.identity_ledger[0].state = InstanceState::Retired {
            reason: InstanceRetirementReason::UserDeleted,
        };
        state_override.faces.remove(0);
        assert!(identity_lineage_matches(&graph, &state_override));

        let different = identity_context(&[first]);
        assert!(!identity_lineage_matches(&graph, &different));
        assert!(!identity_lineage_matches(
            &describe_regions(&masks),
            &context
        ));
        assert!(!identity_lineage_matches(
            &describe_regions(&masks),
            &identity_context(&[])
        ));
    }

    #[test]
    fn identity_overlay_uses_project_states_and_prunes_inactive_owner_relations() {
        let first = instance_id(1);
        let second = instance_id(2);
        let sidecar = identity_context(&[first, second]);
        let masks = masks(None, Some(vec![1; 8]), 2, [0, 1, -1, -1]);
        let mut graph = describe_regions_with_context(&masks, Some(&sidecar));
        let mut dependent = graph
            .nodes
            .iter()
            .find(|node| node.id == RegionId(21))
            .unwrap()
            .clone();
        dependent.id = RegionId(99);
        dependent.owner = None;
        dependent.parents = vec![RegionId(20)];
        graph.nodes.push(dependent);
        graph.validate().unwrap();

        let mut project = identity_context(&[second]);
        project
            .identity_ledger
            .push(pm_ai::reconcile::IdentityRecord {
                id: first,
                state: InstanceState::Retired {
                    reason: InstanceRetirementReason::UserDeleted,
                },
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            });
        project.identity_ledger.sort_by_key(|record| record.id);

        let overlaid = overlay_region_identity(&graph, &project);
        assert_eq!(overlaid.schema_version, 2);
        assert_eq!(overlaid.instances, identity_nodes(&project));
        assert!(overlaid.nodes.iter().all(|node| node.owner != Some(first)));
        assert_eq!(
            overlaid
                .nodes
                .iter()
                .find(|node| node.id == RegionId(21))
                .and_then(|node| node.owner),
            Some(second)
        );
        assert!(overlaid
            .nodes
            .iter()
            .find(|node| node.id == RegionId(99))
            .unwrap()
            .parents
            .is_empty());
        overlaid.validate().unwrap();
    }

    #[test]
    fn canonical_graph_owners_compile_slots_by_current_identity_without_touching_rgba() {
        let first = instance_id(1);
        let second = instance_id(2);
        let original = identity_context(&[first, second]);
        let masks = masks(None, Some(vec![1, 2, 3, 4, 5, 6, 7, 8]), 2, [0, 1, -1, -1]);
        let graph = describe_regions_with_context(&masks, Some(&original));
        assert_eq!(graph.schema_version, 2);
        assert_eq!(
            graph
                .instances
                .iter()
                .map(|node| node.id)
                .collect::<Vec<_>>(),
            vec![first, second]
        );
        assert!(graph
            .nodes
            .iter()
            .filter(|node| node.id.0 < 20)
            .all(|node| node.owner.is_none()));
        assert_eq!(
            graph
                .nodes
                .iter()
                .find(|node| node.id == RegionId(20))
                .unwrap()
                .owner,
            Some(first)
        );
        assert_eq!(
            graph
                .nodes
                .iter()
                .find(|node| node.id == RegionId(21))
                .unwrap()
                .owner,
            Some(second)
        );

        let reordered = identity_context(&[second, first]);
        let adapted = runtime_masks_for_context(&masks, &graph, Some(&reordered));
        assert_eq!(adapted.body_slot_face_indices, [1, 0, -1, -1]);
        assert_eq!(adapted.body_rgba, masks.body_rgba);
        assert_eq!(adapted.face_rgba, masks.face_rgba);
    }

    #[test]
    fn owner_aware_slots_do_not_fallback_for_missing_retired_or_pruned_owners() {
        let first = instance_id(1);
        let second = instance_id(2);
        let original = identity_context(&[first, second]);
        let masks = masks(None, Some(vec![1; 8]), 2, [0, 1, -1, -1]);
        let mut graph = describe_regions_with_context(&masks, Some(&original));
        graph.nodes.retain(|node| node.id != RegionId(21));

        let mut current = identity_context(&[second]);
        current
            .identity_ledger
            .push(pm_ai::reconcile::IdentityRecord {
                id: first,
                state: InstanceState::Retired {
                    reason: InstanceRetirementReason::UserDeleted,
                },
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            });
        current.identity_ledger.sort_by_key(|record| record.id);
        assert_eq!(
            compile_body_slot_face_indices(&masks, &graph, Some(&current)),
            [-1; 4]
        );
        assert_eq!(
            compile_body_slot_face_indices(&masks, &graph, None),
            [-1; 4]
        );

        let legacy = describe_regions(&masks);
        assert_eq!(
            compile_body_slot_face_indices(&masks, &legacy, Some(&current)),
            masks.body_slot_face_indices
        );
    }

    #[test]
    fn bindings_keep_lips_and_hair_alpha_semantics_distinct() {
        let face = vec![0, 0, 0, 128, 0, 0, 0, 255];
        let masks = masks(Some(face), None, 0, [-1; 4]);
        let bindings = legacy_region_bindings(&masks);
        let lips = bindings
            .iter()
            .find(|binding| binding.kind == RegionKind::Lips)
            .unwrap();
        let hair = bindings
            .iter()
            .find(|binding| binding.kind == RegionKind::Hair)
            .unwrap();
        assert_eq!(lips.channel, LegacyChannel::Alpha);
        assert_eq!(lips.predicate, LegacyValuePredicate::AtLeast(192));
        assert_eq!(lips.coverage_decode, LegacyCoverageDecode::Normalized);
        assert_eq!(lips.sampling, LegacySampling::Linear);
        assert_eq!(hair.channel, LegacyChannel::Alpha);
        assert_eq!(hair.predicate, LegacyValuePredicate::Exact(128));
        assert_eq!(hair.coverage_decode, LegacyCoverageDecode::Binary);
        assert_eq!(hair.sampling, LegacySampling::Nearest);

        let graph = describe_regions(&masks);
        let lips_node = graph
            .nodes
            .iter()
            .find(|node| node.kind == RegionKind::Lips)
            .unwrap();
        let hair_node = graph
            .nodes
            .iter()
            .find(|node| node.kind == RegionKind::Hair)
            .unwrap();
        assert!(matches!(
            lips_node.state,
            RegionState::Ready {
                coverage: CoverageSummary::NonZero
            }
        ));
        assert!(matches!(
            hair_node.state,
            RegionState::Ready {
                coverage: CoverageSummary::NonZero
            }
        ));
    }

    #[test]
    fn publishes_face_only_legacy_body_and_four_person_instances() {
        let sink = RecordingSink::default();
        let face_only = masks(Some(vec![0; 8]), None, 0, [-1; 4]);
        assert_eq!(legacy_region_bindings(&face_only).len(), 5);
        publish_runtime_masks(&sink, &face_only).unwrap();
        assert_eq!(
            sink.calls.borrow().as_slice(),
            [Call::Face(2, 1, vec![0; 8]), Call::BodyDisabled]
        );

        sink.calls.borrow_mut().clear();
        let legacy = masks(None, Some(vec![9, 1, 2, 3, 8, 4, 5, 6]), 1, [-1; 4]);
        let legacy_bindings = legacy_region_bindings(&legacy);
        assert_eq!(legacy_bindings.len(), 1);
        assert_eq!(legacy_bindings[0].scope, LegacyRegionScope::Global);
        assert_eq!(legacy_bindings[0].channel, LegacyChannel::Red);
        publish_runtime_masks(&sink, &legacy).unwrap();
        assert_eq!(
            sink.calls.borrow().as_slice(),
            [Call::FaceDisabled, Call::BodyLegacy(2, 1, vec![9, 8])]
        );

        sink.calls.borrow_mut().clear();
        let instances = masks(None, Some(vec![1, 2, 3, 4, 5, 6, 7, 8]), 2, [0, 1, 2, 3]);
        let instance_bindings = legacy_region_bindings(&instances);
        assert_eq!(instance_bindings.len(), 4);
        for (slot, binding) in instance_bindings.iter().enumerate() {
            assert_eq!(
                binding.scope,
                LegacyRegionScope::BodySlot {
                    slot: slot as u8,
                    legacy_face_index: slot as u8,
                }
            );
        }
        publish_runtime_masks(&sink, &instances).unwrap();
        assert_eq!(
            sink.calls.borrow().as_slice(),
            [
                Call::FaceDisabled,
                Call::BodyInstances(2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 2, 3])
            ]
        );
    }

    #[test]
    fn ready_zero_coverage_keeps_full_size_texture_while_empty_disables() {
        let sink = RecordingSink::default();
        let zero = masks(Some(vec![0; 8]), None, 0, [-1; 4]);
        assert!(matches!(
            zero.face_state,
            RegionState::Ready {
                coverage: CoverageSummary::Zero
            }
        ));
        publish_runtime_masks(&sink, &zero).unwrap();
        assert_eq!(sink.calls.borrow()[0], Call::Face(2, 1, vec![0; 8]));

        sink.calls.borrow_mut().clear();
        let empty = masks(None, None, 0, [-1; 4]);
        let empty_graph = describe_regions(&empty);
        assert!(empty_graph
            .nodes
            .iter()
            .all(|node| matches!(node.state, RegionState::Empty)));
        publish_runtime_masks(&sink, &empty).unwrap();
        assert_eq!(
            sink.calls.borrow().as_slice(),
            [Call::FaceDisabled, Call::BodyDisabled]
        );
    }

    #[test]
    fn source_pixel_graph_extent_is_independent_from_proxy_texture_extent() {
        let masks = RuntimeMasks::from_analysis_with_source(
            6000,
            4000,
            1024,
            683,
            Some(vec![0; 1024 * 683 * 4]),
            RegionState::Empty,
            None,
            RegionState::Empty,
            0,
            [-1; 4],
        );
        validate_runtime_masks(&masks).unwrap();
        let graph = describe_regions(&masks);
        assert!(graph.nodes.iter().all(|node| {
            node.coordinate_space == CoordinateSpace::SourcePixels
                && node.extent
                    == RegionExtent {
                        x: 0,
                        y: 0,
                        width: 6000,
                        height: 4000,
                    }
        }));

        let sink = RecordingSink::default();
        publish_runtime_masks(&sink, &masks).unwrap();
        assert!(matches!(sink.calls.borrow()[0], Call::Face(1024, 683, _)));
    }

    #[test]
    fn invalid_bundle_performs_no_sink_calls() {
        let invalid_bundles = [
            RuntimeMasks::from_analysis(
                0,
                1,
                None,
                RegionState::Empty,
                None,
                RegionState::Empty,
                0,
                [-1; 4],
            ),
            masks(Some(vec![0; 7]), None, 0, [-1; 4]),
            masks(None, Some(vec![0; 7]), 1, [-1; 4]),
            masks(None, Some(vec![0; 8]), 3, [-1; 4]),
            masks(None, Some(vec![0; 8]), 2, [0, 8, -1, -1]),
        ];
        for invalid in invalid_bundles {
            let sink = RecordingSink::default();
            assert!(publish_runtime_masks(&sink, &invalid).is_err());
            assert!(sink.calls.borrow().is_empty());
        }
    }

    #[test]
    fn ready_coverage_must_match_full_size_payload() {
        let mut zero_declared_nonzero = masks(Some(vec![0; 8]), None, 0, [-1; 4]);
        zero_declared_nonzero.face_state = RegionState::Ready {
            coverage: CoverageSummary::NonZero,
        };
        assert!(validate_runtime_masks(&zero_declared_nonzero).is_err());

        let mut nonzero_declared_zero = masks(None, Some(vec![1; 8]), 1, [-1; 4]);
        nonzero_declared_zero.body_state = RegionState::Ready {
            coverage: CoverageSummary::Zero,
        };
        assert!(validate_runtime_masks(&nonzero_declared_zero).is_err());

        let mut unknown = masks(Some(vec![0; 8]), None, 0, [-1; 4]);
        unknown.face_state = RegionState::Ready {
            coverage: CoverageSummary::Unknown,
        };
        assert!(validate_runtime_masks(&unknown).is_err());
    }

    #[test]
    fn cache_completion_requires_both_artifacts_to_be_ready_or_empty() {
        let ready_zero = masks(Some(vec![0; 8]), None, 0, [-1; 4]);
        assert!(ready_zero.is_completed_cache_hit());
        assert!(masks(None, None, 0, [-1; 4]).is_completed_cache_hit());

        for state in [
            RegionState::Missing,
            RegionState::Failed {
                code: "inference".into(),
            },
            RegionState::Stale,
        ] {
            let mut face_incomplete = masks(None, None, 0, [-1; 4]);
            face_incomplete.face_state = state.clone();
            assert!(!face_incomplete.is_completed_cache_hit());

            let mut body_incomplete = masks(None, None, 0, [-1; 4]);
            body_incomplete.body_state = state;
            assert!(!body_incomplete.is_completed_cache_hit());
        }
    }

    #[test]
    fn hydration_rejects_graph_extent_outside_source_pixels() {
        let mut store = RuntimeRegionStore::with_budget(64);
        let masks = RuntimeMasks::from_analysis_with_source(
            8,
            6,
            2,
            1,
            Some(vec![1; 8]),
            RegionState::Empty,
            None,
            RegionState::Empty,
            0,
            [-1; 4],
        );
        let mut graph = describe_regions(&masks);
        graph.nodes[0].extent.x = 7;
        graph.nodes[0].extent.width = 2;
        assert!(store.hydrate("a".into(), masks, graph).is_err());
        assert!(store.get("a").is_none());
    }

    #[test]
    fn persisted_hydration_preserves_canonical_graph_and_source_identity() {
        let mut store = RuntimeRegionStore::with_budget(64);
        let masks = masks(Some(vec![1; 8]), None, 0, [-1; 4]);
        let mut graph = describe_regions(&masks);
        graph.nodes[0].provenance.revision = "sidecar-canonical-v7".into();
        let inserted = store
            .hydrate_persisted(
                "/photos/a.jpg".into(),
                Some("source-a".into()),
                masks,
                graph.clone(),
            )
            .unwrap();
        assert_eq!(inserted.graph.as_ref(), &graph);
        assert!(store.get_for_source("/photos/a.jpg", "source-b").is_none());
        let hydrated = store.get_for_source("/photos/a.jpg", "source-a").unwrap();
        assert!(Arc::ptr_eq(&inserted.graph, &hydrated.graph));
        assert_eq!(hydrated.source_key.as_deref(), Some("source-a"));
    }

    #[test]
    fn clear_drops_every_runtime_entry_without_invalidating_held_snapshots() {
        let mut store = RuntimeRegionStore::with_budget(64);
        let held = store
            .insert("a".into(), masks(Some(vec![1; 8]), None, 0, [-1; 4]))
            .unwrap();
        store
            .insert("b".into(), masks(Some(vec![2; 8]), None, 0, [-1; 4]))
            .unwrap();

        store.clear();
        assert!(store.paths().is_empty());
        assert!(store.get("a").is_none());
        assert_eq!(held.face_rgba.as_deref(), Some(&[1; 8][..]));
    }

    #[test]
    fn store_preserves_mru_budget_and_arc_snapshots() {
        let mut store = RuntimeRegionStore::with_budget(16);
        let a = store
            .insert("a".into(), masks(Some(vec![1; 8]), None, 0, [-1; 4]))
            .unwrap();
        store
            .insert("b".into(), masks(Some(vec![2; 8]), None, 0, [-1; 4]))
            .unwrap();
        assert_eq!(store.paths(), vec!["a", "b"]);
        assert!(Arc::ptr_eq(&a, &store.get("a").unwrap()));
        assert_eq!(store.paths(), vec!["b", "a"]);

        let held = store.get("a").unwrap();
        store
            .insert("c".into(), masks(Some(vec![3; 8]), None, 0, [-1; 4]))
            .unwrap();
        assert_eq!(store.paths(), vec!["a", "c"]);
        store
            .insert(
                "d".into(),
                masks(Some(vec![4; 8]), Some(vec![4; 8]), 1, [-1; 4]),
            )
            .unwrap();
        assert_eq!(store.paths(), vec!["d"]);
        assert_eq!(held.face_rgba.as_ref().unwrap()[0], 1);
    }

    #[test]
    fn invalid_replacement_preserves_existing_entry_mru_and_used_bytes() {
        let mut store = RuntimeRegionStore::with_budget(64);
        let original = store
            .insert("a".into(), masks(Some(vec![1; 8]), None, 0, [-1; 4]))
            .unwrap();
        store
            .insert("b".into(), masks(Some(vec![2; 8]), None, 0, [-1; 4]))
            .unwrap();
        assert!(Arc::ptr_eq(&original, &store.get("a").unwrap()));
        let paths_before = store.paths();
        let used_bytes_before = store.total_bytes();

        let invalid = masks(Some(vec![9; 7]), None, 0, [-1; 4]);
        assert!(store.insert("a".into(), invalid).is_err());
        assert_eq!(store.paths(), paths_before);
        assert_eq!(store.total_bytes(), used_bytes_before);

        let retained = store.get("a").unwrap();
        assert!(Arc::ptr_eq(&retained, &original));
        assert_eq!(retained.face_rgba.as_deref(), Some(&[1; 8][..]));
    }

    #[test]
    fn deleting_face_remaps_cached_body_slots_and_snapshot_graph_shares_payload() {
        let mut store = RuntimeRegionStore::default();
        let inserted = store
            .insert(
                "photo".into(),
                masks(None, Some(vec![1; 8]), 2, [1, 0, 3, -1]),
            )
            .unwrap();
        let snapshot = store.snapshot("photo").unwrap();
        assert!(Arc::ptr_eq(&inserted, &snapshot.masks));
        assert!(!snapshot.graph.nodes.is_empty());

        let updated = store.remap_deleted_face("photo", 0, None, None).unwrap();
        assert_eq!(updated.masks.body_slot_face_indices, [0, -1, 2, -1]);
        assert_eq!(snapshot.masks.body_slot_face_indices, [1, 0, 3, -1]);
    }

    #[test]
    fn identity_delete_prunes_owner_and_recompiles_slots_with_snapshot_cow() {
        let first = instance_id(1);
        let second = instance_id(2);
        let original = identity_context(&[first, second]);
        let masks = masks(None, Some(vec![9; 8]), 2, [0, 1, -1, -1]);
        let graph = describe_regions_with_context(&masks, Some(&original));
        let mut store = RuntimeRegionStore::default();
        let inserted = store.hydrate("photo".into(), masks, graph).unwrap();
        let held = inserted.clone();

        let mut current = identity_context(&[second]);
        current
            .identity_ledger
            .push(pm_ai::reconcile::IdentityRecord {
                id: first,
                state: InstanceState::Retired {
                    reason: InstanceRetirementReason::UserDeleted,
                },
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            });
        current.identity_ledger.sort_by_key(|record| record.id);
        let updated = store
            .remap_deleted_face("photo", 0, Some(first), Some(&current))
            .unwrap();

        assert_eq!(updated.masks.body_slot_face_indices, [-1, 0, -1, -1]);
        assert_eq!(updated.masks.body_rgba.as_deref(), Some(&[9; 8][..]));
        assert_eq!(held.masks.body_slot_face_indices, [0, 1, -1, -1]);
        assert!(updated
            .graph
            .nodes
            .iter()
            .all(|node| node.owner != Some(first)));
        assert!(updated.graph.instances.iter().any(|instance| {
            instance.id == first
                && instance.state
                    == InstanceState::Retired {
                        reason: InstanceRetirementReason::UserDeleted,
                    }
        }));
    }
}
