// SPDX-License-Identifier: Apache-2.0

//! Native streaming runtime (`--features streaming`).
//!
//! Provides bounded record-batch buffer ingestion, event-time
//! tumbling/hopping/session windows with watermark compaction, atomic
//! Chandy-Lamport checkpointing, and two-phase exactly-once sink coordination.

pub mod checkpoint;
pub mod exactly_once;
pub mod ingestion;
pub mod window;

pub use checkpoint::{CheckpointState, CheckpointStore, EpochBarrier};
pub use exactly_once::{SinkPhase, SinkTransaction, StreamingPipeline, TwoPhaseSinkCoordinator};
pub use ingestion::{
    FlushReason, FlushedBatch, RecordBatchBuffer, SourceOffset, StreamRecord, StreamSourceKind,
    DEFAULT_FLUSH_BYTES, DEFAULT_FLUSH_INTERVAL_MS,
};
pub use window::{
    ClosedWindow, SessionBucket, StatefulWindowEngine, WindowKey, WindowKind, WindowStateSnapshot,
};
