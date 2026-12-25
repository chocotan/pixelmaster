use super::ImageEpoch;
use crate::aux::ai_region::{
    OwnedModelExecutor, OwnedPreparedAiInput, OwnedTensorBundle, TensorValues,
};
use anyhow::{ensure, Result};
use pm_render_contract::{AiTransaction, TensorDirection, TensorModel};
use std::collections::{HashSet, VecDeque};

#[cfg(test)]
#[path = "cache_raw_timing_tests.rs"]
mod raw_timing_tests;

#[derive(Clone, Debug, Default)]
pub struct PredictionStats {
    pub model_calls: u64,
    pub cache_hits: u64,
    pub repeated_model_calls: u64,
    pub distinct_model_tiles: u64,
    pub cache_peak_bytes: u64,
}
fn copy_values(values: &[f32]) -> Result<Vec<f32>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(values.len())?;
    copy.extend_from_slice(values);
    Ok(copy)
}
struct Entry {
    transaction: AiTransaction,
    input: Vec<f32>,
    output: Vec<f32>,
}
impl Entry {
    fn bytes(&self) -> u64 {
        (self.input.len() + self.output.len()) as u64 * 4
    }
}
/// Scoped to one immutable image epoch, exact weights and caller session identity.
/// Cached values are real executor outputs, never developed pixels or reference data.
pub(super) struct PredictionCache<'a> {
    inner: &'a mut dyn OwnedModelExecutor,
    epoch: ImageEpoch,
    limit: u64,
    bytes: u64,
    entries: VecDeque<Entry>,
    inferred: HashSet<u64>,
    pub stats: PredictionStats,
}
impl<'a> PredictionCache<'a> {
    pub fn new(inner: &'a mut dyn OwnedModelExecutor, epoch: &ImageEpoch, limit: u64) -> Self {
        Self {
            inner,
            epoch: epoch.clone(),
            limit,
            bytes: 0,
            entries: VecDeque::new(),
            inferred: HashSet::new(),
            stats: PredictionStats::default(),
        }
    }
}
impl OwnedModelExecutor for PredictionCache<'_> {
    fn model(&self) -> TensorModel {
        self.inner.model()
    }
    fn execute_owned(&mut self, prepared: OwnedPreparedAiInput) -> Result<OwnedTensorBundle> {
        prepared.validate()?;
        let t = prepared.transaction.clone();
        let mut epoch = t.clone();
        epoch.request_id = self.epoch.transaction.request_id;
        epoch.transform = self.epoch.transaction.transform.clone();
        ensure!(
            epoch == self.epoch.transaction,
            "prediction cache epoch differs"
        );
        let values = prepared.bundle.values();
        if let Some(i) = self.entries.iter().position(|e| {
            e.transaction.transform == t.transform
                && e.input.len() == values.len()
                && e.input
                    .iter()
                    .zip(values)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        }) {
            let entry = self.entries.remove(i).unwrap();
            let output = copy_values(&entry.output)?;
            self.entries.push_back(entry);
            self.stats.cache_hits += 1;
            return OwnedTensorBundle::pack(
                &t,
                TensorDirection::Output,
                vec![TensorValues {
                    slot: 0,
                    shape: vec![1, 3, 1024, 1024],
                    values: output,
                }],
            );
        }
        let input = copy_values(values)?;
        let output = self.inner.execute_owned(prepared)?;
        t.validate_bundle(output.descriptor(), TensorDirection::Output)?;
        let (shape, values) = output.nchw(0)?;
        ensure!(
            shape == [1, 3, 1024, 1024] && values.iter().all(|v| v.is_finite()),
            "invalid real RAW prediction"
        );
        self.stats.model_calls += 1;
        self.inferred.try_reserve(1)?;
        if !self.inferred.insert(t.transform.identity) {
            self.stats.repeated_model_calls += 1;
        }
        self.stats.distinct_model_tiles = self.inferred.len() as u64;
        let bytes = (input.len() + values.len()) as u64 * 4;
        ensure!(bytes <= self.limit, "prediction exceeds cache bound");
        while self.bytes > self.limit - bytes {
            self.bytes -= self.entries.pop_front().unwrap().bytes();
        }
        self.entries.try_reserve(1)?;
        self.entries.push_back(Entry {
            transaction: t,
            input,
            output: copy_values(values)?,
        });
        self.bytes += bytes;
        self.stats.cache_peak_bytes = self.stats.cache_peak_bytes.max(self.bytes);
        Ok(output)
    }
}
