// SPDX-License-Identifier: Apache-2.0

//! Stateful event-time window engine (`Tumbling`, `Hopping`, `Session`) with
//! watermark advancement, late-record dropping, and in-place compaction.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{BoltError, BoltResult};
use crate::streaming::ingestion::StreamRecord;

/// Windowing strategy supported by [`StatefulWindowEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowKind {
    /// Fixed, non-overlapping windows of width `size_ms`.
    Tumbling { size_ms: i64 },
    /// Overlapping sliding windows of width `size_ms` advancing every `slide_ms`.
    Hopping { size_ms: i64, slide_ms: i64 },
    /// Per-key inactivity-gap windows that merge while gaps are `<= gap_ms`.
    Session { gap_ms: i64 },
}

/// Canonical identifier for a keyed `[start_ms, end_ms)` window pane.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WindowKey {
    /// Grouping key.
    pub key: String,
    /// Inclusive window start timestamp (epoch ms).
    pub start_ms: i64,
    /// Exclusive window end timestamp (epoch ms).
    pub end_ms: i64,
}

/// Materialized result emitted when a window closes behind the watermark.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClosedWindow {
    /// Closed window identifier.
    pub window: WindowKey,
    /// Number of records contained in the window.
    pub record_count: u64,
    /// Sum of payload bytes across `records`.
    pub payload_bytes: usize,
    /// Records assigned to this window in deterministic order.
    pub records: Vec<StreamRecord>,
}

impl ClosedWindow {
    fn from_records(window: WindowKey, mut records: Vec<StreamRecord>) -> Self {
        records.sort_by_key(|r| (r.event_time_ms, r.offset.partition, r.offset.offset_or_seq));
        let payload_bytes = records
            .iter()
            .fold(0usize, |acc, r| acc.saturating_add(r.payload.len()));
        Self {
            window,
            record_count: records.len() as u64,
            payload_bytes,
            records,
        }
    }
}

/// Maximum overlapping panes per record allowed for a hopping window.
const MAX_HOPPING_PANES: i64 = 1024;

/// Serializable session bucket stored inside [`WindowStateSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionBucket {
    pub start_ms: i64,
    pub end_ms: i64,
    pub records: Vec<StreamRecord>,
}

/// Serializable snapshot of [`StatefulWindowEngine`] state for checkpointing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowStateSnapshot {
    pub kind: WindowKind,
    pub allowed_lateness_ms: i64,
    pub watermark_ms: i64,
    pub dropped_late_count: u64,
    pub compacted_window_count: u64,
    pub active_fixed: Vec<(WindowKey, Vec<StreamRecord>)>,
    pub active_sessions: Vec<(String, Vec<SessionBucket>)>,
}

/// Event-time stateful window operator with monotonic watermarks and in-place
/// closed-window compaction.
pub struct StatefulWindowEngine {
    kind: WindowKind,
    allowed_lateness_ms: i64,
    watermark_ms: i64,
    dropped_late_count: u64,
    compacted_window_count: u64,
    /// Indexed by `(end_ms, key, start_ms)` so watermark compaction is O(closed).
    active_fixed: BTreeMap<(i64, String, i64), Vec<StreamRecord>>,
    active_sessions: BTreeMap<String, Vec<SessionBucket>>,
}

impl StatefulWindowEngine {
    /// Construct a validated [`StatefulWindowEngine`].
    pub fn new(kind: WindowKind, allowed_lateness_ms: i64) -> BoltResult<Self> {
        if allowed_lateness_ms < 0 {
            return Err(BoltError::Plan(format!(
                "allowed_lateness_ms must be >= 0, got {allowed_lateness_ms}"
            )));
        }
        match kind {
            WindowKind::Tumbling { size_ms } if size_ms <= 0 => {
                return Err(BoltError::Plan(format!(
                    "tumbling size_ms must be > 0, got {size_ms}"
                )));
            }
            WindowKind::Hopping { size_ms, slide_ms } => {
                if size_ms <= 0 || slide_ms <= 0 {
                    return Err(BoltError::Plan(format!(
                        "hopping size_ms ({size_ms}) and slide_ms ({slide_ms}) must be > 0"
                    )));
                }
                if slide_ms > size_ms {
                    return Err(BoltError::Plan(format!(
                        "hopping slide_ms ({slide_ms}) must be <= size_ms ({size_ms})"
                    )));
                }
                if size_ms / slide_ms > MAX_HOPPING_PANES {
                    return Err(BoltError::Plan(format!(
                        "hopping pane count ({}) exceeds max {MAX_HOPPING_PANES}",
                        size_ms / slide_ms
                    )));
                }
            }
            WindowKind::Session { gap_ms } if gap_ms <= 0 => {
                return Err(BoltError::Plan(format!(
                    "session gap_ms must be > 0, got {gap_ms}"
                )));
            }
            _ => {}
        }
        Ok(Self {
            kind,
            allowed_lateness_ms,
            watermark_ms: i64::MIN,
            dropped_late_count: 0,
            compacted_window_count: 0,
            active_fixed: BTreeMap::new(),
            active_sessions: BTreeMap::new(),
        })
    }

    /// Current monotonic watermark timestamp (epoch ms).
    #[inline]
    pub fn watermark_ms(&self) -> i64 {
        self.watermark_ms
    }

    /// Total number of late records dropped past `watermark - allowed_lateness`.
    #[inline]
    pub fn dropped_late_count(&self) -> u64 {
        self.dropped_late_count
    }

    /// Total number of closed windows compacted out of active state.
    #[inline]
    pub fn compacted_window_count(&self) -> u64 {
        self.compacted_window_count
    }

    /// Number of currently open window panes retained in memory.
    pub fn active_window_count(&self) -> usize {
        match self.kind {
            WindowKind::Tumbling { .. } | WindowKind::Hopping { .. } => self.active_fixed.len(),
            WindowKind::Session { .. } => self.active_sessions.values().map(Vec::len).sum(),
        }
    }

    /// Effective closing boundary shared by late-drop and compaction.
    #[inline]
    fn close_cutoff(&self) -> Option<i64> {
        if self.watermark_ms == i64::MIN {
            None
        } else {
            Some(self.watermark_ms.saturating_sub(self.allowed_lateness_ms))
        }
    }

    /// Ingest a single record into its matching active window(s).
    ///
    /// Returns `false` if the record arrived strictly behind
    /// `watermark_ms - allowed_lateness_ms` (or all its windows already closed)
    /// and was dropped.
    pub fn ingest(&mut self, record: StreamRecord) -> bool {
        let cutoff = self.close_cutoff();
        if let Some(c) = cutoff {
            if record.event_time_ms < c {
                self.dropped_late_count = self.dropped_late_count.saturating_add(1);
                return false;
            }
        }

        match self.kind {
            WindowKind::Tumbling { size_ms } => {
                let Some(start_ms) = record
                    .event_time_ms
                    .div_euclid(size_ms)
                    .checked_mul(size_ms)
                else {
                    return false;
                };
                let end_ms = start_ms.saturating_add(size_ms);
                if cutoff.is_some_and(|c| end_ms <= c) {
                    self.dropped_late_count = self.dropped_late_count.saturating_add(1);
                    return false;
                }
                self.active_fixed
                    .entry((end_ms, record.key.clone(), start_ms))
                    .or_default()
                    .push(record);
                true
            }
            WindowKind::Hopping { size_ms, slide_ms } => {
                let Some(last_start) = record
                    .event_time_ms
                    .div_euclid(slide_ms)
                    .checked_mul(slide_ms)
                else {
                    return false;
                };
                let mut start_ms = last_start;
                let mut inserted = false;
                loop {
                    let end_ms = start_ms.saturating_add(size_ms);
                    if end_ms <= record.event_time_ms {
                        break;
                    }
                    if !cutoff.is_some_and(|c| end_ms <= c) {
                        self.active_fixed
                            .entry((end_ms, record.key.clone(), start_ms))
                            .or_default()
                            .push(record.clone());
                        inserted = true;
                    }
                    match start_ms.checked_sub(slide_ms) {
                        Some(prev) => start_ms = prev,
                        None => break,
                    }
                }
                if !inserted {
                    self.dropped_late_count = self.dropped_late_count.saturating_add(1);
                }
                inserted
            }
            WindowKind::Session { gap_ms } => {
                let new_start = record.event_time_ms;
                let new_end = record.event_time_ms.saturating_add(gap_ms);
                let sessions = self.active_sessions.entry(record.key.clone()).or_default();

                // Merge overlapping or adjacent sessions in place.
                let mut merged_start = new_start;
                let mut merged_end = new_end;
                let mut merged_records = vec![record];

                let mut i = 0;
                while i < sessions.len() {
                    if sessions[i].start_ms <= merged_end && merged_start <= sessions[i].end_ms {
                        let s = sessions.swap_remove(i);
                        merged_start = merged_start.min(s.start_ms);
                        merged_end = merged_end.max(s.end_ms);
                        merged_records.extend(s.records);
                    } else {
                        i += 1;
                    }
                }
                sessions.push(SessionBucket {
                    start_ms: merged_start,
                    end_ms: merged_end,
                    records: merged_records,
                });
                sessions.sort_by_key(|b| (b.start_ms, b.end_ms));
                true
            }
        }
    }

    /// Advance the watermark monotonically, closing and compacting in place all
    /// windows with `end_ms <= watermark_ms - allowed_lateness_ms`.
    pub fn advance_watermark(&mut self, watermark_ms: i64) -> Vec<ClosedWindow> {
        if watermark_ms > self.watermark_ms {
            self.watermark_ms = watermark_ms;
        }
        let Some(cutoff) = self.close_cutoff() else {
            return Vec::new();
        };

        let mut closed = Vec::new();
        match self.kind {
            WindowKind::Tumbling { .. } | WindowKind::Hopping { .. } => {
                let remaining = match cutoff.checked_add(1) {
                    Some(next_end) => {
                        self.active_fixed
                            .split_off(&(next_end, String::new(), i64::MIN))
                    }
                    None => BTreeMap::new(),
                };
                let expired = std::mem::replace(&mut self.active_fixed, remaining);
                for ((end_ms, key, start_ms), records) in expired {
                    closed.push(ClosedWindow::from_records(
                        WindowKey {
                            key,
                            start_ms,
                            end_ms,
                        },
                        records,
                    ));
                }
            }
            WindowKind::Session { .. } => {
                for (key, buckets) in &mut self.active_sessions {
                    let mut kept = Vec::with_capacity(buckets.len());
                    for b in buckets.drain(..) {
                        if b.end_ms <= cutoff {
                            closed.push(ClosedWindow::from_records(
                                WindowKey {
                                    key: key.clone(),
                                    start_ms: b.start_ms,
                                    end_ms: b.end_ms,
                                },
                                b.records,
                            ));
                        } else {
                            kept.push(b);
                        }
                    }
                    *buckets = kept;
                    if buckets.capacity() > buckets.len().saturating_mul(2).max(4) {
                        buckets.shrink_to_fit();
                    }
                }
                self.active_sessions
                    .retain(|_, buckets| !buckets.is_empty());
            }
        }

        closed.sort_by(|a, b| a.window.cmp(&b.window));
        self.compacted_window_count = self
            .compacted_window_count
            .saturating_add(closed.len() as u64);
        closed
    }

    /// Capture a serializable snapshot of all active window state.
    pub fn snapshot(&self) -> WindowStateSnapshot {
        let active_fixed = self
            .active_fixed
            .iter()
            .map(|((end_ms, key, start_ms), v)| {
                (
                    WindowKey {
                        key: key.clone(),
                        start_ms: *start_ms,
                        end_ms: *end_ms,
                    },
                    v.clone(),
                )
            })
            .collect();
        let active_sessions = self
            .active_sessions
            .iter()
            .map(|(k, buckets)| (k.clone(), buckets.clone()))
            .collect();
        WindowStateSnapshot {
            kind: self.kind,
            allowed_lateness_ms: self.allowed_lateness_ms,
            watermark_ms: self.watermark_ms,
            dropped_late_count: self.dropped_late_count,
            compacted_window_count: self.compacted_window_count,
            active_fixed,
            active_sessions,
        }
    }

    /// Restore window state from a previously saved snapshot.
    pub fn from_snapshot(snap: WindowStateSnapshot) -> BoltResult<Self> {
        let mut engine = Self::new(snap.kind, snap.allowed_lateness_ms)?;
        engine.watermark_ms = snap.watermark_ms;
        engine.dropped_late_count = snap.dropped_late_count;
        engine.compacted_window_count = snap.compacted_window_count;
        engine.active_fixed = snap
            .active_fixed
            .into_iter()
            .map(|(k, v)| ((k.end_ms, k.key, k.start_ms), v))
            .collect();
        engine.active_sessions = snap.active_sessions.into_iter().collect();
        Ok(engine)
    }
}
