//! Canonical 526-vertex facial UV-atlas displacement engine.
//!
//! Synthesizes a 526-vertex anatomical face mesh from 106-point landmarks using
//! chord-length natural cubic splines, fuses active 280×280 canonical UV offset
//! atlases with a separable 9-tap Gaussian blur and profile yaw damping, and
//! rasterizes backward pixel displacements directly onto the unified dense warp
//! grid with pixel-accurate semantic protection.

mod atlas;
mod field;
mod proximity;
mod spline;
mod topology_526;

pub(crate) use atlas::FaceUvAtlas;
pub(crate) use field::{face_slim_strengths, UvMeshField};
pub(crate) use proximity::neighbor_face_points;
pub(crate) use topology_526::resolve_194_points;
