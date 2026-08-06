//! Core scheduling: task queue, project/DAG state, presets.
//! Placeholder for M0 — see docs/02-技术方案.md §6.1.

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
