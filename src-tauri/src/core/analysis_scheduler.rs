use image::RgbImage;
use pm_domain::SourceFingerprint;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub const DEFAULT_ANALYSIS_QUEUE_CAPACITY: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AnalysisPriority {
    Background,
    Demand,
    Neighbor,
    Current,
}

#[derive(Debug, Clone)]
pub struct AnalysisSeed {
    pub source: SourceFingerprint,
    pub source_width: u32,
    pub source_height: u32,
    pub rgb: RgbImage,
    /// Project/library geometry wins over derived sidecar geometry.
    pub project_ai: Option<pm_ai::AIContext>,
}

#[derive(Debug, Clone)]
pub struct AnalysisJob {
    pub absolute_path: String,
    pub generation: u64,
    pub priority: AnalysisPriority,
    seed: Option<Arc<AnalysisSeed>>,
    cancelled: Arc<AtomicBool>,
}

impl AnalysisJob {
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn seed(&self) -> Option<Arc<AnalysisSeed>> {
        self.seed.clone()
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

impl PartialEq for AnalysisJob {
    fn eq(&self, other: &Self) -> bool {
        self.absolute_path == other.absolute_path
            && self.generation == other.generation
            && self.priority == other.priority
    }
}

impl Eq for AnalysisJob {}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnalysisQueueMetrics {
    pub accepted: u64,
    pub deduplicated: u64,
    pub evicted: u64,
    pub dropped: u64,
    pub completed: u64,
    pub max_depth: usize,
}

#[derive(Debug, Clone)]
struct QueuedJob {
    job: AnalysisJob,
    sequence: u64,
}

#[derive(Debug)]
pub struct AnalysisScheduler {
    capacity: usize,
    queue: Vec<QueuedJob>,
    generations: HashMap<String, u64>,
    active: Option<AnalysisJob>,
    next_generation: u64,
    next_sequence: u64,
    worker_running: bool,
    metrics: AnalysisQueueMetrics,
}

impl Default for AnalysisScheduler {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_ANALYSIS_QUEUE_CAPACITY)
    }
}

impl AnalysisScheduler {
    pub fn with_capacity(capacity: usize) -> Self {
        assert!(capacity > 0, "analysis queue capacity must be non-zero");
        Self {
            capacity,
            queue: Vec::with_capacity(capacity),
            generations: HashMap::new(),
            active: None,
            next_generation: 1,
            next_sequence: 1,
            worker_running: false,
            metrics: AnalysisQueueMetrics::default(),
        }
    }

    pub fn enqueue(
        &mut self,
        absolute_path: String,
        priority: AnalysisPriority,
    ) -> Option<AnalysisJob> {
        self.enqueue_with_seed(absolute_path, priority, None)
    }

    /// Enqueue a new revision for a source path. A seed is owned directly by its bounded job and
    /// drops with deduplication, eviction, invalidation, or completion.
    pub fn enqueue_with_seed(
        &mut self,
        absolute_path: String,
        priority: AnalysisPriority,
        seed: Option<AnalysisSeed>,
    ) -> Option<AnalysisJob> {
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1).max(1);

        if priority == AnalysisPriority::Current {
            self.cancel_active_for_current();
            for queued in &mut self.queue {
                if queued.job.priority == AnalysisPriority::Current
                    && queued.job.absolute_path != absolute_path
                {
                    queued.job.priority = AnalysisPriority::Neighbor;
                }
            }
        }
        if let Some(position) = self
            .queue
            .iter()
            .position(|queued| queued.job.absolute_path == absolute_path)
        {
            let removed = self.queue.remove(position).job;
            self.cleanup_job_identity(&removed);
            self.metrics.deduplicated += 1;
        }

        if self.queue.len() == self.capacity {
            let worst = self
                .queue
                .iter()
                .enumerate()
                .min_by_key(|(_, queued)| (queued.job.priority, std::cmp::Reverse(queued.sequence)))
                .map(|(index, queued)| (index, queued.job.priority));
            match worst {
                Some((index, queued_priority)) if priority > queued_priority => {
                    let evicted = self.queue.remove(index).job;
                    self.cleanup_job_identity(&evicted);
                    self.metrics.evicted += 1;
                }
                _ => {
                    self.metrics.dropped += 1;
                    return None;
                }
            }
        }

        let job = AnalysisJob {
            absolute_path: absolute_path.clone(),
            generation,
            priority,
            seed: seed.map(Arc::new),
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        self.generations.insert(absolute_path, generation);
        self.queue.push(QueuedJob {
            job: job.clone(),
            sequence: self.next_sequence,
        });
        self.next_sequence = self.next_sequence.wrapping_add(1).max(1);
        self.metrics.accepted += 1;
        self.metrics.max_depth = self.metrics.max_depth.max(self.queue.len());
        Some(job)
    }

    /// Select a cache hit without scheduling inference. It invalidates only an older revision of
    /// the same source; unrelated prefetch work may still finish into the content-addressed cache.
    pub fn supersede_without_enqueue(&mut self, absolute_path: &str) {
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.absolute_path == absolute_path)
        {
            let active = self.active.as_ref().unwrap().clone();
            active.cancel();
            self.cleanup_job_identity(&active);
            self.active.as_mut().unwrap().seed = None;
        }
        for queued in &mut self.queue {
            if queued.job.priority == AnalysisPriority::Current
                && queued.job.absolute_path != absolute_path
            {
                queued.job.priority = AnalysisPriority::Neighbor;
            }
        }
        self.remove_queued_path(absolute_path, true);
        self.generations.remove(absolute_path);
    }

    /// Invalidate user-mutated geometry so an older derived snapshot cannot publish over it.
    pub fn invalidate_path(&mut self, absolute_path: &str) {
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.absolute_path == absolute_path)
        {
            let active = self.active.as_ref().unwrap().clone();
            active.cancel();
            self.cleanup_job_identity(&active);
            self.active.as_mut().unwrap().seed = None;
        }
        self.remove_queued_path(absolute_path, false);
        self.generations.remove(absolute_path);
    }

    /// Cancel every known revision before replacing the project/library namespace. The active job
    /// remains installed until its worker calls `finish`, so the sole worker claim is released by
    /// the normal drain-loop path.
    pub fn invalidate_all(&mut self) {
        if let Some(active) = self.active.as_mut() {
            active.cancel();
            active.seed = None;
        }
        for queued in &mut self.queue {
            queued.job.cancel();
            queued.job.seed = None;
        }
        self.queue.clear();
        self.generations.clear();
    }

    fn cancel_active_for_current(&mut self) {
        let Some(active) = self.active.as_ref() else {
            return;
        };
        let active = active.clone();
        active.cancel();
        self.cleanup_job_identity(&active);
        self.active.as_mut().unwrap().seed = None;
    }

    fn remove_queued_path(&mut self, absolute_path: &str, count_deduplicated: bool) {
        if let Some(position) = self
            .queue
            .iter()
            .position(|queued| queued.job.absolute_path == absolute_path)
        {
            let removed = self.queue.remove(position).job;
            self.cleanup_job_identity(&removed);
            if count_deduplicated {
                self.metrics.deduplicated += 1;
            }
        }
    }

    fn cleanup_job_identity(&mut self, job: &AnalysisJob) {
        if self.generations.get(&job.absolute_path).copied() == Some(job.generation) {
            self.generations.remove(&job.absolute_path);
        }
    }

    /// Atomically claim the sole worker. Callers spawn a drain loop only when this returns true.
    pub fn claim_worker(&mut self) -> bool {
        if self.worker_running {
            false
        } else {
            self.worker_running = true;
            true
        }
    }

    /// Pop the highest priority job, FIFO within a priority. Emptying the queue releases the
    /// worker claim in the same critical section, preventing a lost wakeup with enqueue.
    pub fn pop_or_release_worker(&mut self) -> Option<AnalysisJob> {
        let Some(index) = self
            .queue
            .iter()
            .enumerate()
            .max_by_key(|(_, queued)| (queued.job.priority, std::cmp::Reverse(queued.sequence)))
            .map(|(index, _)| index)
        else {
            self.active = None;
            self.worker_running = false;
            return None;
        };
        let job = self.queue.remove(index).job;
        self.active = Some(job.clone());
        Some(job)
    }

    pub fn is_latest(&self, path: &str, generation: u64) -> bool {
        self.generations.get(path).copied() == Some(generation)
            && self.active.as_ref().is_some_and(|active| {
                active.absolute_path == path
                    && active.generation == generation
                    && !active.is_cancelled()
            })
    }

    pub fn finish(&mut self, job: &AnalysisJob) {
        if self.active.as_ref().is_some_and(|active| {
            active.absolute_path == job.absolute_path && active.generation == job.generation
        }) {
            self.active = None;
        }
        self.cleanup_job_identity(job);
        self.metrics.completed += 1;
    }

    pub fn metrics(&self) -> AnalysisQueueMetrics {
        self.metrics
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    #[cfg(test)]
    fn generation_count(&self) -> usize {
        self.generations.len()
    }

    #[cfg(test)]
    fn seed_count(&self) -> usize {
        self.queue
            .iter()
            .filter(|queued| queued.job.seed.is_some())
            .count()
            + usize::from(
                self.active
                    .as_ref()
                    .is_some_and(|active| active.seed.is_some()),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> SourceFingerprint {
        SourceFingerprint {
            schema_version: pm_domain::SOURCE_FINGERPRINT_SCHEMA_VERSION,
            content_sha256: "a".repeat(64),
            byte_len: 1,
            orientation: 1,
            decoder_route: "raster".into(),
            decoder_revision: "decoder".into(),
            profile_revision: "profile".into(),
            crop_revision: "crop".into(),
        }
    }

    fn seed(value: u8) -> AnalysisSeed {
        AnalysisSeed {
            source: source(),
            source_width: 1,
            source_height: 1,
            rgb: RgbImage::from_pixel(1, 1, image::Rgb([value; 3])),
            project_ai: None,
        }
    }

    #[test]
    fn current_precedes_neighbor_and_fifo_is_stable() {
        let mut queue = AnalysisScheduler::with_capacity(8);
        queue.enqueue("neighbor-a".into(), AnalysisPriority::Neighbor);
        queue.enqueue("background".into(), AnalysisPriority::Background);
        queue.enqueue("current".into(), AnalysisPriority::Current);
        queue.enqueue("neighbor-b".into(), AnalysisPriority::Neighbor);
        let job = queue.pop_or_release_worker().unwrap();
        assert_eq!(job.absolute_path, "current");
        queue.finish(&job);
        let job = queue.pop_or_release_worker().unwrap();
        assert_eq!(job.absolute_path, "neighbor-a");
        queue.finish(&job);
        let job = queue.pop_or_release_worker().unwrap();
        assert_eq!(job.absolute_path, "neighbor-b");
        queue.finish(&job);
        let job = queue.pop_or_release_worker().unwrap();
        assert_eq!(job.absolute_path, "background");
        queue.finish(&job);
    }

    #[test]
    fn duplicate_path_supersedes_generation_without_growing_queue() {
        let mut queue = AnalysisScheduler::with_capacity(4);
        let first = queue
            .enqueue("a".into(), AnalysisPriority::Neighbor)
            .unwrap();
        let latest = queue
            .enqueue("a".into(), AnalysisPriority::Current)
            .unwrap();
        assert_eq!(queue.len(), 1);
        assert!(first.is_cancelled() || queue.generations.get("a") != Some(&first.generation));
        assert_eq!(queue.metrics().deduplicated, 1);
        assert_eq!(queue.pop_or_release_worker().unwrap(), latest);
        assert!(queue.is_latest("a", latest.generation));
    }

    #[test]
    fn large_background_batches_and_all_identity_maps_remain_bounded() {
        for total in [500, 1_000] {
            let mut queue = AnalysisScheduler::with_capacity(32);
            for index in 0..total {
                queue.enqueue(format!("background-{index}"), AnalysisPriority::Background);
            }
            assert_eq!(queue.len(), 32);
            assert_eq!(queue.generation_count(), 32);
            assert_eq!(queue.metrics().max_depth, 32);
            assert_eq!(queue.metrics().accepted, 32);
            assert_eq!(queue.metrics().dropped, total - 32);

            let current = queue
                .enqueue_with_seed("current".into(), AnalysisPriority::Current, Some(seed(7)))
                .unwrap();
            assert_eq!(queue.len(), 32);
            assert_eq!(queue.generation_count(), 32);
            assert_eq!(queue.seed_count(), 1);
            assert_eq!(queue.metrics().evicted, 1);
            assert_eq!(queue.pop_or_release_worker().unwrap(), current);
            assert!(current.seed().is_some());
            queue.finish(&current);

            while let Some(job) = queue.pop_or_release_worker() {
                queue.finish(&job);
            }
            assert_eq!(queue.metrics().completed, 32);
            assert_eq!(queue.generation_count(), 0);
            assert_eq!(queue.seed_count(), 0);
            assert!(!queue.worker_running);
        }
    }

    #[test]
    fn active_neighbor_is_cooperatively_superseded_by_new_current() {
        let mut queue = AnalysisScheduler::with_capacity(8);
        let neighbor = queue
            .enqueue_with_seed("neighbor".into(), AnalysisPriority::Neighbor, Some(seed(1)))
            .unwrap();
        assert_eq!(queue.pop_or_release_worker().unwrap(), neighbor);
        assert!(queue.is_latest("neighbor", neighbor.generation));

        let current = queue
            .enqueue_with_seed("current".into(), AnalysisPriority::Current, Some(seed(2)))
            .unwrap();
        assert!(neighbor.is_cancelled());
        assert!(!queue.is_latest("neighbor", neighbor.generation));
        assert_eq!(queue.seed_count(), 1);
        queue.finish(&neighbor);
        assert_eq!(queue.pop_or_release_worker().unwrap(), current);
        assert!(queue.is_latest("current", current.generation));
    }

    #[test]
    fn current_cancels_active_background_but_cache_hit_keeps_unrelated_prefetch() {
        let mut queue = AnalysisScheduler::with_capacity(8);
        let background = queue
            .enqueue("background".into(), AnalysisPriority::Background)
            .unwrap();
        queue.pop_or_release_worker().unwrap();
        queue
            .enqueue("current".into(), AnalysisPriority::Current)
            .unwrap();
        assert!(background.is_cancelled());
        queue.finish(&background);

        let prefetch = queue.pop_or_release_worker().unwrap();
        assert_eq!(prefetch.absolute_path, "current");
        queue.supersede_without_enqueue("different-cache-hit");
        assert!(!prefetch.is_cancelled());
        assert!(queue.is_latest("current", prefetch.generation));
        queue.finish(&prefetch);
    }

    #[test]
    fn invalidation_cleans_queued_and_active_seed_generations() {
        let mut queue = AnalysisScheduler::with_capacity(2);
        let active = queue
            .enqueue_with_seed("a".into(), AnalysisPriority::Current, Some(seed(1)))
            .unwrap();
        queue.pop_or_release_worker().unwrap();
        queue.invalidate_path("a");
        assert!(active.is_cancelled());
        assert_eq!(queue.seed_count(), 0);
        assert_eq!(queue.generation_count(), 0);
        queue.finish(&active);

        queue
            .enqueue_with_seed("b".into(), AnalysisPriority::Current, Some(seed(2)))
            .unwrap();
        queue.supersede_without_enqueue("b");
        assert_eq!(queue.len(), 0);
        assert_eq!(queue.seed_count(), 0);
        assert_eq!(queue.generation_count(), 0);
    }

    #[test]
    fn invalidate_all_cancels_and_drops_all_seeds_until_worker_releases_normally() {
        let mut queue = AnalysisScheduler::with_capacity(4);
        let active = queue
            .enqueue_with_seed("active".into(), AnalysisPriority::Current, Some(seed(1)))
            .unwrap();
        assert!(queue.claim_worker());
        assert_eq!(queue.pop_or_release_worker().unwrap(), active);
        let queued = queue
            .enqueue_with_seed("queued".into(), AnalysisPriority::Neighbor, Some(seed(2)))
            .unwrap();

        queue.invalidate_all();
        assert!(active.is_cancelled());
        assert!(queued.is_cancelled());
        assert_eq!(queue.len(), 0);
        assert_eq!(queue.seed_count(), 0);
        assert_eq!(queue.generation_count(), 0);
        assert!(queue.worker_running);

        queue.finish(&active);
        assert!(queue.pop_or_release_worker().is_none());
        assert!(!queue.worker_running);
        assert!(queue.claim_worker());
    }

    #[test]
    fn only_one_worker_claim_exists_and_empty_pop_releases_it() {
        let mut queue = AnalysisScheduler::with_capacity(2);
        assert!(queue.claim_worker());
        assert!(!queue.claim_worker());
        assert!(queue.pop_or_release_worker().is_none());
        assert!(queue.claim_worker());
    }
}
