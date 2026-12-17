//! Declarative capability-to-port resolution and target-driven DAG planning.
//!
//! Separates logical dependency topology from runtime execution waves:
//! 1. Pre-load graph validation rejects empty/duplicate nodes, conflicting port writers,
//!    unbound inputs, and cycles before any weight or GPU resource is acquired.
//! 2. Request-level reverse-walk pruning selects only the minimal subgraph required by the
//!    requested target ports, stopping at already-ready ports.
//! 3. Topological wave partitioning groups mutually independent nodes into parallelizable
//!    waves while preserving explicit directed edges for upstream-pixel cascades.

use super::{ImmutableRenderRequest, MaterialError};
use crate::{
    retouch::{self, StageId, COUNT, EXEC_ORDER, STAGE_SPECS},
    runtime::{RenderContext, RenderKind},
    Recipe,
};
use pm_ai::{analyzer::AnalysisScope, model_paths::ModelCatalogSnapshot};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
};

/// Logical node contract in a validated dependency graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphNodeSpec {
    pub id: &'static str,
    pub order: i32,
    pub inputs: Vec<&'static str>,
    pub outputs: Vec<&'static str>,
}

/// Mutually independent nodes whose inputs are satisfied by pre-ready ports or earlier waves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionWave {
    pub wave_index: usize,
    pub node_ids: Vec<&'static str>,
}

/// Request-level pruned schedule derived from a validated [`DependencyGraph`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExecutionPlan {
    waves: Vec<ExecutionWave>,
    execution_order: Vec<&'static str>,
    included: HashSet<&'static str>,
    wave_of: HashMap<&'static str, usize>,
    remaining_depth: HashMap<&'static str, usize>,
}

impl ExecutionPlan {
    pub fn waves(&self) -> &[ExecutionWave] {
        &self.waves
    }

    pub fn execution_order(&self) -> &[&'static str] {
        &self.execution_order
    }

    pub fn contains(&self, node_id: &str) -> bool {
        self.included.contains(node_id)
    }

    pub fn wave_of(&self, node_id: &str) -> Option<usize> {
        self.wave_of.get(node_id).copied()
    }

    pub fn remaining_depth(&self, node_id: &str) -> Option<usize> {
        self.remaining_depth.get(node_id).copied()
    }

    pub fn is_empty(&self) -> bool {
        self.execution_order.is_empty()
    }
}

/// Validated directed acyclic graph mapping logical ports to their unique trusted producers.
#[derive(Clone, Debug)]
pub struct DependencyGraph {
    nodes: Vec<GraphNodeSpec>,
    node_index: HashMap<&'static str, usize>,
    port_writer: HashMap<&'static str, usize>,
    external_ports: HashSet<&'static str>,
}

impl DependencyGraph {
    /// Validate node uniqueness, port writer exclusivity, input bindings, and full acyclicity.
    pub fn build(
        nodes: Vec<GraphNodeSpec>,
        external_ports: &[&'static str],
    ) -> Result<Self, MaterialError> {
        let mut node_index = HashMap::with_capacity(nodes.len());
        let mut port_writer = HashMap::new();
        let external_set: HashSet<&'static str> = external_ports.iter().copied().collect();

        for (index, node) in nodes.iter().enumerate() {
            if node.id.is_empty() || node_index.insert(node.id, index).is_some() {
                return Err(MaterialError::ContractMismatch("empty/duplicate stage id"));
            }
            if node.outputs.is_empty() {
                return Err(MaterialError::ContractMismatch("graph node produces no port"));
            }
            for &port in &node.outputs {
                if port.is_empty() || port_writer.insert(port, index).is_some() {
                    return Err(MaterialError::ContractMismatch("conflicting port writer"));
                }
            }
        }

        for node in &nodes {
            for &input in &node.inputs {
                if !port_writer.contains_key(input) && !external_set.contains(input) {
                    return Err(MaterialError::ContractMismatch("missing stage dependency"));
                }
            }
        }

        // Full-graph 3-color DFS cycle detection (0 = unvisited, 1 = visiting, 2 = done).
        let mut color = vec![0u8; nodes.len()];
        fn visit(
            idx: usize,
            nodes: &[GraphNodeSpec],
            port_writer: &HashMap<&'static str, usize>,
            color: &mut [u8],
        ) -> Result<(), MaterialError> {
            color[idx] = 1;
            for &input in &nodes[idx].inputs {
                if let Some(&pred) = port_writer.get(input) {
                    match color[pred] {
                        1 => {
                            return Err(MaterialError::ContractMismatch(
                                "cyclic stage dependencies",
                            ));
                        }
                        0 => visit(pred, nodes, port_writer, color)?,
                        _ => {}
                    }
                }
            }
            color[idx] = 2;
            Ok(())
        }
        for idx in 0..nodes.len() {
            if color[idx] == 0 {
                visit(idx, &nodes, &port_writer, &mut color)?;
            }
        }

        Ok(Self {
            nodes,
            node_index,
            port_writer,
            external_ports: external_set,
        })
    }

    /// Reverse-walk from requested target ports, stopping at `pre_ready_ports`, and partition
    /// the pruned active subgraph into topological parallelizable waves.
    pub fn plan_for_ports(
        &self,
        target_ports: &[&'static str],
        pre_ready_ports: &[&'static str],
    ) -> Result<ExecutionPlan, MaterialError> {
        let pre_ready: HashSet<&'static str> = pre_ready_ports.iter().copied().collect();
        let mut selected = Vec::new();
        let mut selected_set = HashSet::new();
        let mut visiting = HashSet::new();

        fn walk(
            port: &'static str,
            graph: &DependencyGraph,
            pre_ready: &HashSet<&'static str>,
            selected: &mut Vec<usize>,
            selected_set: &mut HashSet<usize>,
            visiting: &mut HashSet<usize>,
        ) -> Result<(), MaterialError> {
            if pre_ready.contains(port) || graph.external_ports.contains(port) {
                return Ok(());
            }
            let Some(&idx) = graph.port_writer.get(port) else {
                return Err(MaterialError::ContractMismatch("unbound target port"));
            };
            if selected_set.contains(&idx) {
                return Ok(());
            }
            if !visiting.insert(idx) {
                return Err(MaterialError::ContractMismatch("cyclic stage dependencies"));
            }
            for &input in &graph.nodes[idx].inputs {
                walk(input, graph, pre_ready, selected, selected_set, visiting)?;
            }
            visiting.remove(&idx);
            selected_set.insert(idx);
            selected.push(idx);
            Ok(())
        }

        for &port in target_ports {
            walk(
                port,
                self,
                &pre_ready,
                &mut selected,
                &mut selected_set,
                &mut visiting,
            )?;
        }

        if selected.is_empty() {
            return Ok(ExecutionPlan::default());
        }

        // Longest remaining path inside the pruned active subgraph (producers come before consumers).
        let mut depth_by_idx: HashMap<usize, usize> = HashMap::with_capacity(selected.len());
        let mut consumers: HashMap<usize, Vec<usize>> = HashMap::with_capacity(selected.len());
        for &idx in &selected {
            for &input in &self.nodes[idx].inputs {
                if pre_ready.contains(input) {
                    continue;
                }
                if let Some(&pred) = self.port_writer.get(input) {
                    if selected_set.contains(&pred) {
                        consumers.entry(pred).or_default().push(idx);
                    }
                }
            }
        }
        for &idx in selected.iter().rev() {
            let max_child = consumers
                .get(&idx)
                .into_iter()
                .flatten()
                .filter_map(|child| depth_by_idx.get(child).copied())
                .max()
                .unwrap_or(0);
            depth_by_idx.insert(idx, max_child + 1);
        }

        // Topological wave assignment: wave(u) = 0 if no selected predecessor, else 1 + max(wave(pred)).
        let mut wave_by_idx: HashMap<usize, usize> = HashMap::with_capacity(selected.len());
        let mut wave_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &idx in &selected {
            let wave = self.nodes[idx]
                .inputs
                .iter()
                .filter(|&&input| !pre_ready.contains(input))
                .filter_map(|&input| self.port_writer.get(input).copied())
                .filter_map(|pred| wave_by_idx.get(&pred).copied())
                .map(|w| w + 1)
                .max()
                .unwrap_or(0);
            wave_by_idx.insert(idx, wave);
            wave_groups.entry(wave).or_default().push(idx);
        }

        let mut waves = Vec::with_capacity(wave_groups.len());
        let mut execution_order = Vec::with_capacity(selected.len());
        let mut included = HashSet::with_capacity(selected.len());
        let mut wave_of = HashMap::with_capacity(selected.len());
        let mut remaining_depth = HashMap::with_capacity(selected.len());

        for (wave_index, mut members) in wave_groups {
            members.sort_by_key(|&idx| (Reverse(depth_by_idx[&idx]), self.nodes[idx].order, idx));
            let mut node_ids = Vec::with_capacity(members.len());
            for idx in members {
                let id = self.nodes[idx].id;
                node_ids.push(id);
                execution_order.push(id);
                included.insert(id);
                wave_of.insert(id, wave_index);
                remaining_depth.insert(id, depth_by_idx[&idx]);
            }
            waves.push(ExecutionWave {
                wave_index,
                node_ids,
            });
        }

        Ok(ExecutionPlan {
            waves,
            execution_order,
            included,
            wave_of,
            remaining_depth,
        })
    }

    /// Convenience planner when each node's canonical port matches its node ID.
    pub fn plan_for_nodes(
        &self,
        target_node_ids: &[&'static str],
        pre_ready_nodes: &[&'static str],
    ) -> Result<ExecutionPlan, MaterialError> {
        for &id in target_node_ids {
            if !self.node_index.contains_key(id) && !pre_ready_nodes.contains(&id) {
                return Err(MaterialError::ContractMismatch("unknown target stage"));
            }
        }
        self.plan_for_ports(target_node_ids, pre_ready_nodes)
    }

    pub fn terminal_nodes(&self) -> Vec<&'static str> {
        let mut consumed = HashSet::new();
        for node in &self.nodes {
            for &input in &node.inputs {
                if let Some(&pred) = self.port_writer.get(input) {
                    consumed.insert(pred);
                }
            }
        }
        self.nodes
            .iter()
            .enumerate()
            .filter(|(idx, _)| !consumed.contains(idx))
            .map(|(_, node)| node.id)
            .collect()
    }
}

/// Pruned, pre-validated retouch execution schedule separating logical DAG waves from `EXEC_ORDER`.
#[derive(Clone, Debug)]
pub(crate) struct RetouchSchedule {
    pub waves: Vec<Vec<usize>>,
    pub wave_of_stage: [usize; COUNT],
    pub remaining_depth: [usize; COUNT],
    pub included: [bool; COUNT],
}

impl RetouchSchedule {
    /// Build and validate the retouch dependency graph from `STAGE_SPECS::earlier_dependencies()`
    /// and prune to only the active/requested stages for this frame.
    pub(crate) fn plan(
        active: &[bool; COUNT],
        filter: Option<&[bool; COUNT]>,
    ) -> Result<Self, MaterialError> {
        let mut active_indices = Vec::new();
        for &idx in &EXEC_ORDER {
            if active[idx] && filter.is_none_or(|mask| mask[idx]) {
                active_indices.push(idx);
            }
        }
        if active_indices.is_empty() {
            return Ok(Self {
                waves: Vec::new(),
                wave_of_stage: [0; COUNT],
                remaining_depth: [0; COUNT],
                included: [false; COUNT],
            });
        }

        let mut is_active = [false; COUNT];
        for &idx in &active_indices {
            is_active[idx] = true;
        }
        let mut id_to_index = HashMap::with_capacity(active_indices.len());
        let mut nodes = Vec::with_capacity(active_indices.len());
        for (exec_pos, &idx) in EXEC_ORDER.iter().enumerate() {
            if !is_active[idx] {
                continue;
            }
            let spec = STAGE_SPECS[idx];
            let id = spec.id.component_id();
            id_to_index.insert(id, idx);
            let inputs = spec
                .earlier_dependencies()
                .filter(|dep| is_active[dep.index()])
                .map(|dep| dep.component_id())
                .collect();
            nodes.push(GraphNodeSpec {
                id,
                order: exec_pos as i32,
                inputs,
                outputs: vec![id],
            });
        }
        let graph = DependencyGraph::build(nodes, &[])?;
        let targets: Vec<&'static str> = active_indices
            .iter()
            .map(|&idx| STAGE_SPECS[idx].id.component_id())
            .collect();
        let plan = graph.plan_for_nodes(&targets, &[])?;

        let mut wave_of_stage = [0usize; COUNT];
        let mut remaining_depth = [0usize; COUNT];
        let mut included = [false; COUNT];
        let mut waves = Vec::with_capacity(plan.waves().len());
        for wave in plan.waves() {
            let mut stage_indices = Vec::with_capacity(wave.node_ids.len());
            for &id in &wave.node_ids {
                let idx = id_to_index[id];
                wave_of_stage[idx] = wave.wave_index;
                remaining_depth[idx] = plan.remaining_depth(id).unwrap_or(1);
                included[idx] = true;
                stage_indices.push(idx);
            }
            waves.push(stage_indices);
        }

        Ok(Self {
            waves,
            wave_of_stage,
            remaining_depth,
            included,
        })
    }
}

/// Logical material target ports requested by active recipe capabilities.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TargetPort {
    SourcePixels,
    SourceMetadata,
    AnalysisBase,
    AnalysisFull,
    RawAiDenoise,
    RetouchStage(&'static str),
}

/// Trusted producer and optional pinned catalog binding for a required [`TargetPort`].
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProducerBinding {
    pub port: TargetPort,
    pub producer: &'static str,
    pub model_binding_digest: Option<[u8; 32]>,
}

/// Declarative mapping from active request capabilities to target ports and pinned bindings.
/// Unenabled features produce zero bindings and never alter unrelated result keys.
#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestCapabilityPlan {
    pub bindings: Vec<ProducerBinding>,
}

impl RequestCapabilityPlan {
    pub fn resolve(
        recipe: &Recipe,
        context: &RenderContext,
        retouch_dir: Option<&Path>,
        analysis_scope: Option<AnalysisScope>,
        catalog: Option<&ModelCatalogSnapshot>,
    ) -> Self {
        let mut bindings = vec![
            ProducerBinding {
                port: TargetPort::SourcePixels,
                producer: "SourceProvider/combined-read-metadata-decode-v1",
                model_binding_digest: None,
            },
            ProducerBinding {
                port: TargetPort::SourceMetadata,
                producer: "ReadFile/combined-source-alias",
                model_binding_digest: None,
            },
        ];

        if !context.neutral {
            if let Some(scope) = analysis_scope {
                let (port, producer) = match scope {
                    AnalysisScope::Base => (TargetPort::AnalysisBase, "NativePhotoAnalyzer/base-v1"),
                    AnalysisScope::Full => (TargetPort::AnalysisFull, "NativePhotoAnalyzer/combined-v1"),
                };
                bindings.push(ProducerBinding {
                    port,
                    producer,
                    model_binding_digest: catalog.map(|c| c.fingerprint(scope)),
                });
            }

            if recipe.params.ai_denoise_amount > 0.0 {
                bindings.push(ProducerBinding {
                    port: TargetPort::RawAiDenoise,
                    producer: "RawNindDenoise/v1",
                    model_binding_digest: catalog.and_then(|c| c.binding_digest("raw_nind")),
                });
            }

            if context.retouch_active || context.kind == RenderKind::Export {
                let strengths = retouch::released_degrees(&recipe.params, retouch_dir);
                for &idx in &EXEC_ORDER {
                    if strengths[idx] != 0.0 {
                        if let Some(id) = StageId::from_index(idx) {
                            bindings.push(ProducerBinding {
                                port: TargetPort::RetouchStage(id.component_id()),
                                producer: id.spec().preset.key(),
                                model_binding_digest: None,
                            });
                        }
                    }
                }
            }
        }

        Self { bindings }
    }
}

/// Optional foundation analysis stages that are pruned when `request.analysis().is_none()`.
pub(super) fn is_foundation_analysis_stage(id: &str) -> bool {
    matches!(
        id,
        "CombinedPhotoAnalysis"
            | "FaceDetection"
            | "Landmark"
            | "BodyPose"
            | "BodySeg"
            | "FaceSeg"
            | "SemanticBank"
    )
}

pub(super) fn target_stages_for_request(
    graph: &DependencyGraph,
    request: &ImmutableRenderRequest,
) -> Vec<&'static str> {
    let include_analysis = request.analysis().is_some();
    if include_analysis {
        return graph.terminal_nodes();
    }
    // Prune foundation analysis stages when the request does not require analysis.
    let mut targets: Vec<&'static str> = graph
        .nodes
        .iter()
        .filter(|node| !is_foundation_analysis_stage(node.id))
        .filter(|node| {
            // Keep nodes that are terminal within the non-analysis subgraph.
            !graph.nodes.iter().any(|consumer| {
                !is_foundation_analysis_stage(consumer.id)
                    && consumer.inputs.contains(&node.id)
            })
        })
        .map(|node| node.id)
        .collect();
    if targets.is_empty() {
        targets = graph.terminal_nodes();
    }
    targets
}
