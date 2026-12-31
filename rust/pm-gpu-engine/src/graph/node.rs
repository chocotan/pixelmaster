use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum NodeId {
    SourcePyramid,
    GeomWarp,
    DenoiseDehaze,
    PortraitReferences,
    PortraitBeauty,
    SkinToneLut,
    PortraitRelight,
    ToneFields,
    ToneExposureLocal,
    BeautyMakeup,
    ColorGradeFinish,
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct NodeRoi {
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub mip: u32,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NodeKey {
    pub node: NodeId,
    pub upstream: u64,
    pub parameters: u64,
    pub sidecars: u64,
    pub roi: NodeRoi,
}

impl NodeKey {
    pub fn fingerprint(self) -> u64 {
        fingerprint(&self)
    }
}

pub fn fingerprint(value: &impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DirtyMask(u16);

impl DirtyMask {
    pub fn bits(self) -> u16 {
        self.0
    }
    pub fn insert(&mut self, node: NodeId) {
        self.0 |= 1 << node as u8;
    }
    pub fn contains(self, node: NodeId) -> bool {
        self.0 & (1 << node as u8) != 0
    }
}

pub trait RenderPassNode {
    fn id(&self) -> NodeId;
    fn parameters(&self) -> &[u8];
    fn sidecar_hash(&self) -> u64 {
        0
    }
    fn is_identity(&self) -> bool;
    fn output_format(&self) -> wgpu::TextureFormat {
        wgpu::TextureFormat::Rgba16Float
    }
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> anyhow::Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;
    fn chain(changed: Option<NodeId>) -> Vec<NodeKey> {
        let mut upstream = fingerprint(&(7u64, 3u64));
        let roi = NodeRoi {
            width: 1024,
            height: 683,
            canvas_width: 7008,
            canvas_height: 4672,
            ..Default::default()
        };
        [
            NodeId::SourcePyramid,
            NodeId::GeomWarp,
            NodeId::DenoiseDehaze,
            NodeId::PortraitBeauty,
            NodeId::SkinToneLut,
            NodeId::ToneExposureLocal,
            NodeId::BeautyMakeup,
            NodeId::ColorGradeFinish,
        ]
        .into_iter()
        .map(|node| {
            let key = NodeKey {
                node,
                upstream,
                parameters: u64::from(changed == Some(node)),
                sidecars: 0,
                roi,
            };
            upstream = key.fingerprint();
            key
        })
        .collect()
    }
    #[test]
    fn parameter_changes_invalidate_only_that_stage_and_its_descendants() {
        let original = chain(None);
        for (start, node) in original.iter().enumerate() {
            let edited = chain(Some(node.node));
            for index in 0..original.len() {
                assert_eq!(original[index] == edited[index], index < start);
            }
        }
    }
    #[test]
    fn source_roi_and_sidecar_revisions_are_part_of_the_key() {
        let key = chain(None)[3];
        assert_ne!(
            key.fingerprint(),
            NodeKey {
                upstream: key.upstream + 1,
                ..key
            }
            .fingerprint()
        );
        assert_ne!(
            key.fingerprint(),
            NodeKey { sidecars: 1, ..key }.fingerprint()
        );
        assert_ne!(
            key.fingerprint(),
            NodeKey {
                roi: NodeRoi {
                    origin_x: 1,
                    ..key.roi
                },
                ..key
            }
            .fingerprint()
        );
        let mut dirty = DirtyMask::default();
        dirty.insert(NodeId::ToneExposureLocal);
        assert!(dirty.contains(NodeId::ToneExposureLocal));
        assert!(!dirty.contains(NodeId::PortraitBeauty));
    }
}
