// SPDX-License-Identifier: Apache-2.0

//! Streaming ingestion primitives and bounded record-batch buffering.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Default batch-buffer byte flush threshold (64 MiB).
pub const DEFAULT_FLUSH_BYTES: usize = 64 * 1024 * 1024;

/// Default batch-buffer latency flush budget in milliseconds.
pub const DEFAULT_FLUSH_INTERVAL_MS: u64 = 100;

/// Supported upstream streaming source connectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StreamSourceKind {
    /// Apache Kafka topic/partition stream.
    Kafka,
    /// Redpanda Kafka-compatible stream.
    Redpanda,
    /// Amazon Kinesis Data Stream shard sequence.
    Kinesis,
    /// Apache Spark Structured Streaming micro-batch source.
    SparkStructured,
}

/// Partition-level position in an upstream streaming source.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceOffset {
    /// Topic name (Kafka/Redpanda/Spark) or stream name (Kinesis).
    pub topic_or_stream: String,
    /// Partition or shard identifier.
    pub partition: u32,
    /// Monotonic offset or sequence number within the partition.
    pub offset_or_seq: u64,
}

impl SourceOffset {
    /// Construct a new [`SourceOffset`].
    pub fn new(topic_or_stream: impl Into<String>, partition: u32, offset_or_seq: u64) -> Self {
        Self {
            topic_or_stream: topic_or_stream.into(),
            partition,
            offset_or_seq,
        }
    }

    /// Key uniquely identifying the stream partition.
    pub(crate) fn partition_key(&self) -> (String, u32) {
        (self.topic_or_stream.clone(), self.partition)
    }
}

/// Convert a `(topic_or_stream, partition) -> offset` map into sorted [`SourceOffset`]s.
pub(crate) fn offsets_from_map(map: &BTreeMap<(String, u32), u64>) -> Vec<SourceOffset> {
    map.iter()
        .map(
            |((topic_or_stream, partition), offset_or_seq)| SourceOffset {
                topic_or_stream: topic_or_stream.clone(),
                partition: *partition,
                offset_or_seq: *offset_or_seq,
            },
        )
        .collect()
}

/// Single event ingested from a streaming source.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamRecord {
    /// Source offset identifying this record for checkpointing and dedup.
    pub offset: SourceOffset,
    /// Event timestamp in Unix epoch milliseconds.
    pub event_time_ms: i64,
    /// Partition/window grouping key.
    pub key: String,
    /// Opaque record payload bytes.
    pub payload: Vec<u8>,
}

impl StreamRecord {
    /// Construct a new [`StreamRecord`].
    pub fn new(
        offset: SourceOffset,
        event_time_ms: i64,
        key: impl Into<String>,
        payload: impl Into<Vec<u8>>,
    ) -> Self {
        Self {
            offset,
            event_time_ms,
            key: key.into(),
            payload: payload.into(),
        }
    }

    /// Estimated in-buffer byte footprint for threshold accounting.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.payload
            .len()
            .saturating_add(self.key.len())
            .saturating_add(self.offset.topic_or_stream.len())
            .saturating_add(
                std::mem::size_of::<u32>()
                    + std::mem::size_of::<u64>()
                    + std::mem::size_of::<i64>(),
            )
    }
}

/// Why a [`RecordBatchBuffer`] drained its buffered records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushReason {
    /// Buffered bytes reached or exceeded `flush_bytes`.
    ByteThreshold,
    /// Time since the oldest buffered record reached `flush_interval_ms`.
    LatencyBudget,
    /// An upstream Chandy-Lamport epoch barrier forced an aligned drain.
    EpochBarrier(u64),
}

/// Batch drained from a [`RecordBatchBuffer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlushedBatch {
    /// Buffered records in arrival order.
    pub records: Vec<StreamRecord>,
    /// Total accounted bytes across `records`.
    pub total_bytes: usize,
    /// Trigger that caused the flush.
    pub reason: FlushReason,
    /// Highest offset seen per `(topic_or_stream, partition)` in this batch.
    pub max_offsets: Vec<SourceOffset>,
}

/// Bounded record-batch accumulator that flushes on byte threshold, latency
/// budget, or an epoch barrier.
pub struct RecordBatchBuffer {
    flush_bytes: usize,
    flush_interval: Duration,
    records: Vec<StreamRecord>,
    buffered_bytes: usize,
    first_record_at: Option<Instant>,
    max_offsets: BTreeMap<(String, u32), u64>,
}

impl RecordBatchBuffer {
    /// Create a buffer with the default 64 MiB / 100 ms flush policy.
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_FLUSH_BYTES, DEFAULT_FLUSH_INTERVAL_MS)
    }

    /// Create a buffer with explicit byte and latency flush thresholds.
    pub fn with_limits(flush_bytes: usize, flush_interval_ms: u64) -> Self {
        Self {
            flush_bytes: flush_bytes.max(1),
            flush_interval: Duration::from_millis(flush_interval_ms),
            records: Vec::new(),
            buffered_bytes: 0,
            first_record_at: None,
            max_offsets: BTreeMap::new(),
        }
    }

    /// Configured byte flush threshold.
    #[inline]
    pub fn flush_bytes(&self) -> usize {
        self.flush_bytes
    }

    /// Whether no records are currently buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Push a record using `Instant::now()` for latency tracking.
    pub fn push(&mut self, record: StreamRecord) -> Option<FlushedBatch> {
        self.push_at(record, Instant::now())
    }

    /// Push a record at an explicit timestamp `now`, flushing if either the
    /// byte threshold or latency budget is met.
    pub fn push_at(&mut self, record: StreamRecord, now: Instant) -> Option<FlushedBatch> {
        let size = record.byte_size();
        let pk = record.offset.partition_key();
        self.max_offsets
            .entry(pk)
            .and_modify(|cur| *cur = (*cur).max(record.offset.offset_or_seq))
            .or_insert(record.offset.offset_or_seq);

        if self.first_record_at.is_none() {
            self.first_record_at = Some(now);
        }
        self.buffered_bytes = self.buffered_bytes.saturating_add(size);
        self.records.push(record);

        if self.buffered_bytes >= self.flush_bytes {
            return Some(self.drain(FlushReason::ByteThreshold));
        }
        if let Some(started) = self.first_record_at {
            if now.saturating_duration_since(started) >= self.flush_interval {
                return Some(self.drain(FlushReason::LatencyBudget));
            }
        }
        None
    }

    /// Flush if the buffered batch has reached its latency budget as of `Instant::now()`.
    pub fn poll_flush(&mut self) -> Option<FlushedBatch> {
        self.poll_flush_at(Instant::now())
    }

    /// Flush if the buffered batch has reached its latency budget as of `now`.
    pub fn poll_flush_at(&mut self, now: Instant) -> Option<FlushedBatch> {
        let started = self.first_record_at?;
        if now.saturating_duration_since(started) >= self.flush_interval {
            Some(self.drain(FlushReason::LatencyBudget))
        } else {
            None
        }
    }

    /// Force an aligned flush on a Chandy-Lamport epoch barrier.
    pub fn flush_on_barrier(&mut self, epoch_id: u64) -> FlushedBatch {
        self.drain(FlushReason::EpochBarrier(epoch_id))
    }

    fn drain(&mut self, reason: FlushReason) -> FlushedBatch {
        let records = std::mem::take(&mut self.records);
        let total_bytes = self.buffered_bytes;
        self.buffered_bytes = 0;
        self.first_record_at = None;
        let max_offsets = offsets_from_map(&self.max_offsets);
        self.max_offsets.clear();
        FlushedBatch {
            records,
            total_bytes,
            reason,
            max_offsets,
        }
    }
}

impl Default for RecordBatchBuffer {
    fn default() -> Self {
        Self::new()
    }
}
