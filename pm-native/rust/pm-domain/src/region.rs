use crate::{InstanceId, InstanceNode};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Stable within one RegionGraph. Persistent entity identity is introduced in U5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RegionId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CoordinateSpace {
    SourcePixels,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RegionKind {
    FaceSkin,
    Teeth,
    Eyes,
    Lips,
    Hair,
    BodySkin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionExtent {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionProvenance {
    pub producer: String,
    pub revision: String,
    pub schema_version: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CoverageSummary {
    Unknown,
    Zero,
    NonZero,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "camelCase")]
pub enum RegionState {
    Missing,
    Computing,
    Ready { coverage: CoverageSummary },
    Empty,
    Failed { code: String },
    Stale,
}

impl RegionState {
    /// Ready assets, including zero-coverage fields, and successful empty results
    /// are reusable. Transient and failed states must be recomputed or retried.
    pub fn is_completed_cache_hit(&self) -> bool {
        matches!(self, Self::Ready { .. } | Self::Empty)
    }

    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Failed { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionNode {
    pub id: RegionId,
    pub kind: RegionKind,
    pub coordinate_space: CoordinateSpace,
    pub extent: RegionExtent,
    pub provenance: RegionProvenance,
    pub state: RegionState,
    #[serde(default)]
    pub owner: Option<InstanceId>,
    #[serde(default)]
    pub parents: Vec<RegionId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionGraph {
    pub schema_version: u32,
    #[serde(default)]
    pub instances: Vec<InstanceNode>,
    #[serde(default)]
    pub nodes: Vec<RegionNode>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionGraphError {
    DuplicateId(RegionId),
    DuplicateInstanceId(InstanceId),
    DanglingOwner { node: RegionId, owner: InstanceId },
    DanglingParent { node: RegionId, parent: RegionId },
    SelfParent(RegionId),
    Cycle(RegionId),
}

impl fmt::Display for RegionGraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateId(id) => write!(formatter, "duplicate region id {}", id.0),
            Self::DuplicateInstanceId(id) => write!(formatter, "duplicate instance id {id}"),
            Self::DanglingOwner { node, owner } => {
                write!(
                    formatter,
                    "region {} references missing owner {owner}",
                    node.0
                )
            }
            Self::DanglingParent { node, parent } => {
                write!(
                    formatter,
                    "region {} references missing parent {}",
                    node.0, parent.0
                )
            }
            Self::SelfParent(id) => write!(formatter, "region {} references itself", id.0),
            Self::Cycle(id) => write!(formatter, "region graph contains a cycle at {}", id.0),
        }
    }
}

impl std::error::Error for RegionGraphError {}

impl RegionGraph {
    pub fn validate(&self) -> Result<(), RegionGraphError> {
        let mut instance_ids = HashSet::with_capacity(self.instances.len());
        for instance in &self.instances {
            if !instance_ids.insert(instance.id) {
                return Err(RegionGraphError::DuplicateInstanceId(instance.id));
            }
        }
        let mut indexes = HashMap::with_capacity(self.nodes.len());
        for (index, node) in self.nodes.iter().enumerate() {
            if indexes.insert(node.id, index).is_some() {
                return Err(RegionGraphError::DuplicateId(node.id));
            }
        }

        for node in &self.nodes {
            if let Some(owner) = node.owner {
                if !instance_ids.contains(&owner) {
                    return Err(RegionGraphError::DanglingOwner {
                        node: node.id,
                        owner,
                    });
                }
            }
            for parent in &node.parents {
                if *parent == node.id {
                    return Err(RegionGraphError::SelfParent(node.id));
                }
                if !indexes.contains_key(parent) {
                    return Err(RegionGraphError::DanglingParent {
                        node: node.id,
                        parent: *parent,
                    });
                }
            }
        }

        let mut marks = vec![0u8; self.nodes.len()];
        for index in 0..self.nodes.len() {
            visit(index, &self.nodes, &indexes, &mut marks)?;
        }
        Ok(())
    }
}

fn visit(
    index: usize,
    nodes: &[RegionNode],
    indexes: &HashMap<RegionId, usize>,
    marks: &mut [u8],
) -> Result<(), RegionGraphError> {
    match marks[index] {
        2 => return Ok(()),
        1 => return Err(RegionGraphError::Cycle(nodes[index].id)),
        _ => {}
    }
    marks[index] = 1;
    for parent in &nodes[index].parents {
        let parent_index = indexes[parent];
        if marks[parent_index] == 1 {
            return Err(RegionGraphError::Cycle(*parent));
        }
        visit(parent_index, nodes, indexes, marks)?;
    }
    marks[index] = 2;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provenance() -> RegionProvenance {
        RegionProvenance {
            producer: "legacy-face-parser".into(),
            revision: "model-sha".into(),
            schema_version: 1,
        }
    }

    fn node(id: u64, parents: Vec<u64>, state: RegionState) -> RegionNode {
        RegionNode {
            id: RegionId(id),
            kind: RegionKind::FaceSkin,
            coordinate_space: CoordinateSpace::SourcePixels,
            extent: RegionExtent {
                x: 10,
                y: 20,
                width: 320,
                height: 240,
            },
            provenance: provenance(),
            state,
            owner: None,
            parents: parents.into_iter().map(RegionId).collect(),
        }
    }

    #[test]
    fn graph_roundtrip_preserves_hierarchy_state_and_provenance() {
        let graph = RegionGraph {
            schema_version: 1,
            instances: Vec::new(),
            nodes: vec![
                node(
                    1,
                    vec![],
                    RegionState::Ready {
                        coverage: CoverageSummary::NonZero,
                    },
                ),
                node(2, vec![1], RegionState::Empty),
            ],
        };
        graph.validate().unwrap();

        let json = serde_json::to_string(&graph).unwrap();
        assert!(json.contains("sourcePixels"));
        assert_eq!(serde_json::from_str::<RegionGraph>(&json).unwrap(), graph);
    }

    #[test]
    fn ready_zero_coverage_is_distinct_from_empty_and_both_are_completed() {
        let ready = RegionState::Ready {
            coverage: CoverageSummary::Zero,
        };
        let empty = RegionState::Empty;
        assert_ne!(ready, empty);
        assert!(ready.is_completed_cache_hit());
        assert!(empty.is_completed_cache_hit());

        let ready_json = serde_json::to_string(&ready).unwrap();
        let empty_json = serde_json::to_string(&empty).unwrap();
        assert_ne!(ready_json, empty_json);
        assert_eq!(
            serde_json::from_str::<RegionState>(&ready_json).unwrap(),
            ready
        );
        assert_eq!(
            serde_json::from_str::<RegionState>(&empty_json).unwrap(),
            empty
        );
    }

    #[test]
    fn failed_is_retryable_and_not_a_completed_cache_hit() {
        let failed = RegionState::Failed {
            code: "onnx-run".into(),
        };
        assert!(failed.is_retryable());
        assert!(!failed.is_completed_cache_hit());
        for state in [
            RegionState::Missing,
            RegionState::Computing,
            failed,
            RegionState::Stale,
        ] {
            assert!(!state.is_completed_cache_hit());
        }
    }

    #[test]
    fn validation_rejects_duplicate_ids() {
        let graph = RegionGraph {
            schema_version: 1,
            instances: Vec::new(),
            nodes: vec![
                node(1, vec![], RegionState::Empty),
                node(1, vec![], RegionState::Empty),
            ],
        };
        assert_eq!(
            graph.validate(),
            Err(RegionGraphError::DuplicateId(RegionId(1)))
        );
    }

    #[test]
    fn validation_rejects_dangling_parent_and_self_reference() {
        let dangling = RegionGraph {
            schema_version: 1,
            instances: Vec::new(),
            nodes: vec![node(1, vec![9], RegionState::Empty)],
        };
        assert_eq!(
            dangling.validate(),
            Err(RegionGraphError::DanglingParent {
                node: RegionId(1),
                parent: RegionId(9),
            })
        );

        let self_parent = RegionGraph {
            schema_version: 1,
            instances: Vec::new(),
            nodes: vec![node(1, vec![1], RegionState::Empty)],
        };
        assert_eq!(
            self_parent.validate(),
            Err(RegionGraphError::SelfParent(RegionId(1)))
        );
    }

    #[test]
    fn old_graph_json_defaults_identity_collections() {
        let graph: RegionGraph = serde_json::from_str(
            r#"{"schemaVersion":1,"nodes":[{"id":1,"kind":"faceSkin","coordinateSpace":"sourcePixels","extent":{"x":0,"y":0,"width":1,"height":1},"provenance":{"producer":"legacy","revision":"v1","schemaVersion":1},"state":{"status":"empty"}}]}"#,
        )
        .unwrap();
        assert!(graph.instances.is_empty());
        assert_eq!(graph.nodes[0].owner, None);
        graph.validate().unwrap();
    }

    #[test]
    fn instance_table_rejects_duplicates_and_dangling_owner_but_allows_shared_owner() {
        use crate::{InstanceRetirementReason, InstanceState};
        let id = InstanceId::from_bytes([7; 16]).unwrap();
        let instance = InstanceNode {
            id,
            state: InstanceState::Active,
        };
        let mut first = node(1, vec![], RegionState::Empty);
        first.owner = Some(id);
        let mut second = node(2, vec![], RegionState::Empty);
        second.owner = Some(id);
        let shared = RegionGraph {
            schema_version: 1,
            instances: vec![instance],
            nodes: vec![first.clone(), second],
        };
        shared.validate().unwrap();

        let duplicate = RegionGraph {
            schema_version: 1,
            instances: vec![instance, instance],
            nodes: vec![],
        };
        assert_eq!(
            duplicate.validate(),
            Err(RegionGraphError::DuplicateInstanceId(id))
        );

        let dangling = RegionGraph {
            schema_version: 1,
            instances: vec![InstanceNode {
                id: InstanceId::from_bytes([8; 16]).unwrap(),
                state: InstanceState::Retired {
                    reason: InstanceRetirementReason::UserDeleted,
                },
            }],
            nodes: vec![first],
        };
        assert_eq!(
            dangling.validate(),
            Err(RegionGraphError::DanglingOwner {
                node: RegionId(1),
                owner: id,
            })
        );
    }

    #[test]
    fn validation_rejects_multi_node_cycle() {
        let graph = RegionGraph {
            schema_version: 1,
            instances: Vec::new(),
            nodes: vec![
                node(1, vec![2], RegionState::Empty),
                node(2, vec![3], RegionState::Empty),
                node(3, vec![1], RegionState::Empty),
            ],
        };
        assert!(matches!(graph.validate(), Err(RegionGraphError::Cycle(_))));
    }
}
