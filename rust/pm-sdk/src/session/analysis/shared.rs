//! Process-wide photo generations and Base materials. Delivery credentials stay local.

mod blob_adapter;
mod job;
mod publication;
mod revision;

pub(crate) use publication::Publication;
pub(super) use revision::revision;
