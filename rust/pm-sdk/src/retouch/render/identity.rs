//! Cache identity shared by exact rendering, direct display and relative previews.
use super::*;
use pm_render_contract::ViewportRect;

/// Source, model and mask identities do not depend on the destination texture.
/// Keep the established byte and field order for existing caches.
pub(super) struct MaterialScope {
    origin: String,
    role: u64,
    pub(super) revision: u64,
}

impl MaterialScope {
    pub(super) fn capture(session: &Session, params: &AdjustParams) -> Result<Self> {
        use std::fmt::Write;
        let digest = session.render_l1_material_identity(true)?.0;
        let mut origin = String::with_capacity(digest.len() * 2 + 2);
        for byte in digest {
            write!(&mut origin, "{byte:02x}")?;
        }
        // The published G1 draw changes the actual L1 source. Its install
        // revision is local, but this key is shared across renderer workers.
        if let Some(draw) = session.sync.gingiva_key {
            origin.push_str(":g");
            for byte in draw.digest {
                write!(&mut origin, "{byte:02x}")?;
            }
        }
        origin.push(':');
        origin.push(if params.makeup_protect > 0.5 {
            '1'
        } else {
            '0'
        });
        if crate::retouch::makeup_protect::beard_enabled(params) {
            origin.push('b');
        }
        let mut revision = [0; 8];
        revision.copy_from_slice(&digest[..8]);
        Ok(Self {
            origin,
            role: crate::retouch::role_routing::role_policy_key(params),
            revision: u64::from_le_bytes(revision),
        })
    }

    pub(super) fn non_face(&self, l1: &str) -> String {
        format!("{}:{l1}", self.origin)
    }

    pub(super) fn frame(&self, rect: ViewportRect, l1: &str) -> String {
        let ViewportRect {
            x,
            y,
            width,
            height,
        } = rect;
        format!(
            "{}:{:x}:{x}:{y}:{width}:{height}:{l1}",
            self.origin, self.role
        )
    }

    pub(super) fn geometry(&self, geometry: &str, (width, height): (u32, u32)) -> String {
        format!(
            "{}:{:x}:{geometry}:{width}x{height}",
            self.origin, self.role
        )
    }

    /// Geometry-only changes can reuse disjoint retouch stages. Selection,
    /// crop, role or canvas changes require reprojecting the masks.
    pub(super) fn mask(&self, rect: ViewportRect, params: &AdjustParams) -> String {
        let ViewportRect {
            x,
            y,
            width,
            height,
        } = rect;
        format!(
            "{}:{:x}:{}:{x}:{y}:{width}:{height}:{:?}",
            self.origin,
            self.role,
            params.active_face.to_bits(),
            params.crop
        )
    }
}
