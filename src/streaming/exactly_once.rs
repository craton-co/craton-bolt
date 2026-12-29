// SPDX-License-Identifier: Apache-2.0

//! Two-phase sink coordination and crash-recoverable streaming pipeline.

use std::collections::BTreeMap;

use crate::error::{BoltError, BoltResult};
use crate::streaming::checkpoint::{CheckpointState, CheckpointStore, EpochBarrier};
use crate::streaming::ingestion::{
    offsets_from_map, FlushedBatch, RecordBatchBuffer, SourceOffset, StreamRecord, StreamSourceKind,
};
use crate::streaming::window::{
    ClosedWindow, StatefulWindowEngine, WindowKind, WindowStateSnapshot,
};

/// Phase of a two-phase sink transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkPhase {
    /// Staged and awaiting commit after barrier alignment.
    Prepared,
    /// Durably committed; duplicate commits are ignored.
    Committed,
}

/// One prepared epoch transaction tracked by [`TwoPhaseSinkCoordinator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkTransaction {
    pub txn_id: String,
    pub epoch_id: u64,
    pub closed_windows: Vec<ClosedWindow>,
}

/// Idempotent two-phase sink coordinator enforcing at-most-once commit per epoch.
#[derive(Default)]
pub struct TwoPhaseSinkCoordinator {
    txns: BTreeMap<String, SinkTransaction>,
    last_committed_epoch: Option<u64>,
}

impl TwoPhaseSinkCoordinator {
    /// Create a fresh coordinator with no recorded transactions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministic transaction identifier for `epoch_id`.
    #[inline]
    pub fn txn_id_for_epoch(epoch_id: u64) -> String {
        format!("epoch-{epoch_id}")
    }

    fn parse_epoch_id(txn_id: &str) -> Option<u64> {
        txn_id.strip_prefix("epoch-")?.parse().ok()
    }

    /// Whether `epoch_id` has already been committed (monotonically).
    #[inline]
    pub fn is_committed_epoch(&self, epoch_id: u64) -> bool {
        self.last_committed_epoch
            .is_some_and(|last| epoch_id <= last)
    }

    /// Stage `closed_windows` for `epoch_id` in [`SinkPhase::Prepared`].
    ///
    /// If the epoch was already committed, keeps it committed (idempotent replay).
    pub fn prepare(&mut self, epoch_id: u64, closed_windows: Vec<ClosedWindow>) -> String {
        let txn_id = Self::txn_id_for_epoch(epoch_id);
        if self.is_committed_epoch(epoch_id) {
            return txn_id;
        }
        self.txns.insert(
            txn_id.clone(),
            SinkTransaction {
                txn_id: txn_id.clone(),
                epoch_id,
                closed_windows,
            },
        );
        txn_id
    }

    /// Commit a prepared transaction and return its staged windows exactly once.
    ///
    /// Re-committing an already-committed `txn_id` is a safe no-op returning an
    /// empty `Vec`.
    pub fn commit(&mut self, txn_id: &str) -> BoltResult<Vec<ClosedWindow>> {
        if Self::parse_epoch_id(txn_id).is_some_and(|id| self.is_committed_epoch(id)) {
            return Ok(Vec::new());
        }
        let txn = self
            .txns
            .remove(txn_id)
            .ok_or_else(|| BoltError::Plan(format!("unknown sink transaction '{txn_id}'")))?;
        let last = self
            .last_committed_epoch
            .map_or(txn.epoch_id, |prev| prev.max(txn.epoch_id));
        self.last_committed_epoch = Some(last);
        self.txns.retain(|_, pending| pending.epoch_id > last);
        Ok(txn.closed_windows)
    }

    /// Abort a prepared transaction and discard its staged windows.
    pub fn abort(&mut self, txn_id: &str) -> BoltResult<()> {
        if Self::parse_epoch_id(txn_id).is_some_and(|id| self.is_committed_epoch(id)) {
            return Err(BoltError::Plan(format!(
                "cannot abort committed sink transaction '{txn_id}'"
            )));
        }
        self.txns
            .remove(txn_id)
            .ok_or_else(|| BoltError::Plan(format!("unknown sink transaction '{txn_id}'")))?;
        Ok(())
    }

    /// Current phase of `txn_id`, if known.
    pub fn phase(&self, txn_id: &str) -> Option<SinkPhase> {
        if Self::parse_epoch_id(txn_id).is_some_and(|id| self.is_committed_epoch(id)) {
            return Some(SinkPhase::Committed);
        }
        self.txns
            .contains_key(txn_id)
            .then_some(SinkPhase::Prepared)
    }

    /// Restore the monotonic committed-epoch watermark from a checkpoint.
    pub fn restore_committed_epoch(&mut self, epoch_id: u64) {
        self.last_committed_epoch = Some(
            self.last_committed_epoch
                .map_or(epoch_id, |prev| prev.max(epoch_id)),
        );
    }
}

/// End-to-end streaming pipeline integrating batch-buffer ingestion, event-time
/// windowing, Chandy-Lamport checkpointing, and two-phase sink commits.
pub struct StreamingPipeline {
    source_kind: StreamSourceKind,
    buffer: RecordBatchBuffer,
    windows: StatefulWindowEngine,
    coordinator: TwoPhaseSinkCoordinator,
    checkpoint_store: CheckpointStore,
    applied_offsets: BTreeMap<(String, u32), u64>,
    prepared_snapshots: BTreeMap<String, WindowStateSnapshot>,
    last_checkpoint_epoch: Option<u64>,
}

impl StreamingPipeline {
    /// Construct a fresh streaming pipeline.
    pub fn new(
        source_kind: StreamSourceKind,
        buffer: RecordBatchBuffer,
        window_kind: WindowKind,
        allowed_lateness_ms: i64,
        checkpoint_store: CheckpointStore,
    ) -> BoltResult<Self> {
        Ok(Self {
            source_kind,
            buffer,
            windows: StatefulWindowEngine::new(window_kind, allowed_lateness_ms)?,
            coordinator: TwoPhaseSinkCoordinator::new(),
            checkpoint_store,
            applied_offsets: BTreeMap::new(),
            prepared_snapshots: BTreeMap::new(),
            last_checkpoint_epoch: None,
        })
    }

    /// Recover a pipeline from the latest atomic checkpoint in `checkpoint_store`.
    ///
    /// If no checkpoint exists yet, initializes a clean pipeline. Any
    /// uncommitted pre-crash buffered data or prepared sink transactions are
    /// discarded, and replays at or below checkpointed offsets are deduplicated.
    pub fn recover_from_latest_checkpoint(
        source_kind: StreamSourceKind,
        buffer: RecordBatchBuffer,
        window_kind: WindowKind,
        allowed_lateness_ms: i64,
        checkpoint_store: CheckpointStore,
    ) -> BoltResult<Self> {
        let Some(cp) = checkpoint_store.load_latest()? else {
            return Self::new(
                source_kind,
                buffer,
                window_kind,
                allowed_lateness_ms,
                checkpoint_store,
            );
        };

        let windows = StatefulWindowEngine::from_snapshot(cp.window_state)?;
        let mut coordinator = TwoPhaseSinkCoordinator::new();
        coordinator.restore_committed_epoch(cp.epoch_id);
        let applied_offsets = cp
            .source_offsets
            .into_iter()
            .map(|o| (o.partition_key(), o.offset_or_seq))
            .collect();

        Ok(Self {
            source_kind: cp.source_kind,
            buffer,
            windows,
            coordinator,
            checkpoint_store,
            applied_offsets,
            prepared_snapshots: BTreeMap::new(),
            last_checkpoint_epoch: Some(cp.epoch_id),
        })
    }

    /// Last durably checkpointed epoch id, if any.
    #[inline]
    pub fn last_checkpoint_epoch(&self) -> Option<u64> {
        self.last_checkpoint_epoch
    }

    /// Aligned offsets currently applied by the window engine.
    pub fn current_offsets(&self) -> Vec<SourceOffset> {
        offsets_from_map(&self.applied_offsets)
    }

    /// Read-only access to the underlying window engine.
    #[inline]
    pub fn windows(&self) -> &StatefulWindowEngine {
        &self.windows
    }

    /// Read-only access to the two-phase sink coordinator.
    #[inline]
    pub fn coordinator(&self) -> &TwoPhaseSinkCoordinator {
        &self.coordinator
    }

    /// Buffer a record, applying the batch if a threshold fires.
    pub fn ingest(&mut self, record: StreamRecord) -> Option<FlushedBatch> {
        let flushed = self.buffer.push(record);
        if let Some(ref batch) = flushed {
            self.apply_batch(batch);
        }
        flushed
    }

    /// Flush buffered records if the latency budget has elapsed and apply them.
    pub fn poll_flush(&mut self) -> Option<FlushedBatch> {
        let flushed = self.buffer.poll_flush();
        if let Some(ref batch) = flushed {
            self.apply_batch(batch);
        }
        flushed
    }

    /// Apply a flushed batch into the window engine, skipping already-applied offsets.
    pub fn apply_batch(&mut self, batch: &FlushedBatch) {
        for rec in &batch.records {
            let pk = rec.offset.partition_key();
            if self
                .applied_offsets
                .get(&pk)
                .is_some_and(|&last| rec.offset.offset_or_seq <= last)
            {
                continue;
            }
            let _accepted = self.windows.ingest(rec.clone());
            self.applied_offsets.insert(pk, rec.offset.offset_or_seq);
        }
    }

    /// Flush buffered records on `epoch_id`, advance the watermark, snapshot
    /// aligned window state, and stage closed windows in [`SinkPhase::Prepared`].
    ///
    /// Rejects already-committed or already-prepared `epoch_id`s before
    /// mutating buffered records or window state.
    pub fn prepare_epoch(
        &mut self,
        epoch_id: u64,
        watermark_ms: i64,
    ) -> BoltResult<(EpochBarrier, String)> {
        if self.coordinator.is_committed_epoch(epoch_id) {
            return Err(BoltError::Plan(format!(
                "epoch {epoch_id} is already committed"
            )));
        }
        let expected_txn_id = TwoPhaseSinkCoordinator::txn_id_for_epoch(epoch_id);
        if self.coordinator.phase(&expected_txn_id) == Some(SinkPhase::Prepared) {
            return Err(BoltError::Plan(format!(
                "epoch {epoch_id} is already prepared"
            )));
        }

        let flushed = self.buffer.flush_on_barrier(epoch_id);
        self.apply_batch(&flushed);
        let closed = self.windows.advance_watermark(watermark_ms);
        let window_snapshot = self.windows.snapshot();
        let barrier = EpochBarrier::new(
            epoch_id,
            self.windows.watermark_ms(),
            self.current_offsets(),
        );
        let txn_id = self.coordinator.prepare(epoch_id, closed);
        self.prepared_snapshots
            .insert(txn_id.clone(), window_snapshot);
        Ok((barrier, txn_id))
    }

    /// Atomically persist the checkpoint aligned with `barrier` first, then
    /// commit the prepared epoch transaction so a failed save leaves the
    /// transaction `Prepared` and retryable without losing closed windows.
    pub fn commit_epoch(
        &mut self,
        barrier: &EpochBarrier,
        txn_id: &str,
    ) -> BoltResult<Vec<ClosedWindow>> {
        let expected_txn_id = TwoPhaseSinkCoordinator::txn_id_for_epoch(barrier.epoch_id);
        if txn_id != expected_txn_id {
            return Err(BoltError::Plan(format!(
                "txn_id '{txn_id}' does not match barrier epoch {}",
                barrier.epoch_id
            )));
        }
        if self.coordinator.phase(txn_id) != Some(SinkPhase::Prepared) {
            return Err(BoltError::Plan(format!(
                "sink transaction '{txn_id}' is not in Prepared phase"
            )));
        }
        let window_state = self
            .prepared_snapshots
            .get(txn_id)
            .cloned()
            .ok_or_else(|| BoltError::Plan(format!("missing prepared snapshot for '{txn_id}'")))?;

        let cp = CheckpointState {
            epoch_id: barrier.epoch_id,
            source_kind: self.source_kind,
            source_offsets: barrier.source_offsets.clone(),
            window_state,
        };
        self.checkpoint_store.save(&cp)?;

        let committed = self.coordinator.commit(txn_id)?;
        self.prepared_snapshots
            .retain(|id, _| self.coordinator.phase(id) == Some(SinkPhase::Prepared));
        self.last_checkpoint_epoch = Some(barrier.epoch_id);
        Ok(committed)
    }

    /// Convenience helper combining [`Self::prepare_epoch`] and [`Self::commit_epoch`].
    pub fn seal_epoch(
        &mut self,
        epoch_id: u64,
        watermark_ms: i64,
    ) -> BoltResult<Vec<ClosedWindow>> {
        let (barrier, txn_id) = self.prepare_epoch(epoch_id, watermark_ms)?;
        self.commit_epoch(&barrier, &txn_id)
    }
}
