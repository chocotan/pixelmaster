//! Core scheduling, region assets, project/DAG state and presets.

pub mod analysis_scheduler;
pub mod region_repository;
pub mod regions;

pub mod project {
    /// DAG node parameters + undo/redo history stack (M1).
    #[derive(Debug, Default)]
    pub struct Project;
}

pub mod task_queue {
    /// Producer-consumer export queue with VRAM token bucket (M3).
    #[derive(Debug, Default)]
    pub struct TaskQueue;
}
