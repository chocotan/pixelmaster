//! Source-domain robust statistics. Never run this on S1-warped/S3-modified pixels.
mod measure;
mod skin_owners;
pub use measure::measure_portrait_statistics;
use crate::{passes::skin_tone::SkinMeanSource,uniforms::skin::{ActiveFace,SkinToneStats}};
use anyhow::{ensure,Result};
use pm_render_contract::semantics::PERSON_SLOTS;
#[derive(Clone,Copy,Debug)]
pub enum StatisticsOrigin {Original,DenoiseBlended {amount:f32}}
impl StatisticsOrigin {
    fn amount(self)->Result<f32> {match self {Self::Original=>Ok(0.),Self::DenoiseBlended {amount}=> {ensure!(amount.is_finite()&&amount>0.&&amount<=1.,"portrait statistics require a real positive denoise blend");Ok(amount)}}}
}
#[derive(Clone,Copy,Debug,Eq,PartialEq,Hash)]
pub struct StatisticsKey {
    pub source_id:u64,pub source_revision:u64,pub source_analysis_revision:u64,
    pub mask_revision:u64,pub semantic_revision:u64,pub active_face:i32,pub denoise_bits:u32,
}
impl StatisticsKey {
    pub fn validate(&self)->Result<()> {let amount=f32::from_bits(self.denoise_bits);ensure!(self.source_id>0&&self.source_revision>0&&self.source_analysis_revision>0&&(-1..pm_render_contract::semantics::PERSON_SLOTS as i32).contains(&self.active_face)&&amount.is_finite()&&(0. ..=1.).contains(&amount),"invalid portrait statistics provenance key");Ok(())}
    pub fn new(source:[u64;2],analysis_revision:u64,mask_revision:u64,semantic_revision:u64,active_face:ActiveFace,origin:StatisticsOrigin)->Result<Self> {
        ensure!(source[0]>0&&source[1]>0&&analysis_revision>0,"portrait statistics need source provenance");
        let selected=match active_face {ActiveFace::All=>-1,ActiveFace::Index(i)=> {ensure!(i < pm_render_contract::semantics::PERSON_SLOTS as u32,"portrait statistics activeFace out of range");i as i32}};
        Ok(Self {source_id:source[0],source_revision:source[1],source_analysis_revision:analysis_revision,mask_revision,semantic_revision,active_face:selected,denoise_bits:origin.amount()?.to_bits()})
    }
}
pub struct StatisticsSource<'a> {pub pixels:SkinMeanSource<'a>,pub origin:StatisticsOrigin}
#[derive(Clone,Copy)]
pub struct StatisticsMask<'a> {pub extent:[u32;2],pub channels:u32,pub bytes:&'a [u8]}
#[derive(Clone,Debug)]
pub struct PortraitStatistics {
    key:StatisticsKey,mean:SkinToneStats,deltas:[[f32;4];PERSON_SLOTS+1],
    pub(crate) semantic_layout: Option<([u32;2], u64, u32)>, // extent, padded bytes, slots
    /// Per-person and global eligible face/body sample counts, even for conf=0.
    counts:[[u32;2];PERSON_SLOTS+1],pub eligible_skin_samples:u32,pub has_semantics:bool,
}
impl PortraitStatistics {
    pub(crate) fn semantic_slots(&self) -> u32 {
        self.semantic_layout.map_or(0, |(_, _, slots)| slots)
    }
    pub fn key(&self)->StatisticsKey {self.key}
    pub fn mean(&self) -> SkinToneStats {
        self.mean
    }
    pub fn body_deltas(&self)->&[[f32;4];PERSON_SLOTS+1] {&self.deltas}
    pub fn sample_counts(&self)->&[[u32;2];PERSON_SLOTS+1] {&self.counts}
    pub fn require_key(&self,key:StatisticsKey)->Result<()> {self.key.validate()?;key.validate()?;ensure!(self.key==key,"stale portrait statistics source/mask/selection/denoise key");Ok(())}
}
