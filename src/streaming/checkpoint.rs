// SPDX-License-Identifier: Apache-2.0

//! Chandy-Lamport epoch barriers and atomic durable checkpoint storage.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{BoltError, BoltResult};
use crate::streaming::ingestion::{offsets_from_map, SourceOffset, StreamSourceKind};
use crate::streaming::window::WindowStateSnapshot;

/// Chandy-Lamport epoch barrier aligned with per-partition source offsets.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochBarrier {
    /// Monotonic checkpoint epoch identifier.
    pub epoch_id: u64,
    /// Event-time watermark aligned with this barrier.
    pub watermark_ms: i64,
    /// Canonical sorted list of highest processed offsets per partition.
    pub source_offsets: Vec<SourceOffset>,
}

impl EpochBarrier {
    /// Construct an aligned [`EpochBarrier`], deduplicating offsets per
    /// `(topic_or_stream, partition)` by keeping the maximum `offset_or_seq`.
    pub fn new(epoch_id: u64, watermark_ms: i64, offsets: Vec<SourceOffset>) -> Self {
        let mut aligned: BTreeMap<(String, u32), u64> = BTreeMap::new();
        for off in offsets {
            aligned
                .entry(off.partition_key())
                .and_modify(|cur| *cur = (*cur).max(off.offset_or_seq))
                .or_insert(off.offset_or_seq);
        }
        let source_offsets = offsets_from_map(&aligned);
        Self {
            epoch_id,
            watermark_ms,
            source_offsets,
        }
    }
}

/// Complete durable state required to recover a streaming pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointState {
    pub epoch_id: u64,
    pub source_kind: StreamSourceKind,
    pub source_offsets: Vec<SourceOffset>,
    pub window_state: WindowStateSnapshot,
}

#[derive(Serialize, Deserialize)]
struct CheckpointEnvelope {
    payload_sha256: String,
    payload_json: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn parse_epoch_file(path: &Path) -> Option<u64> {
    let name = path.file_name()?.to_str()?;
    name.strip_prefix("epoch-")?
        .strip_suffix(".json")?
        .parse()
        .ok()
}

/// Atomic filesystem checkpoint store using `tmp` + `sync_all` + `rename`.
#[derive(Clone, Debug)]
pub struct CheckpointStore {
    dir: PathBuf,
}

impl CheckpointStore {
    /// Open or target a checkpoint directory.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Atomically persist `state`, prune superseded checkpoints, and return the
    /// final checkpoint file path.
    pub fn save(&self, state: &CheckpointState) -> BoltResult<PathBuf> {
        fs::create_dir_all(&self.dir)?;

        let payload_json = serde_json::to_string(state)
            .map_err(|e| BoltError::Other(format!("checkpoint serialize failed: {e}")))?;
        let envelope = CheckpointEnvelope {
            payload_sha256: sha256_hex(payload_json.as_bytes()),
            payload_json,
        };
        let bytes = serde_json::to_vec_pretty(&envelope)
            .map_err(|e| BoltError::Other(format!("checkpoint envelope serialize failed: {e}")))?;

        let tmp_path = self.dir.join(format!("epoch-{:020}.tmp", state.epoch_id));
        let final_path = self.dir.join(format!("epoch-{:020}.json", state.epoch_id));

        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;

        // Best-effort directory fsync on Unix so the rename itself is durable.
        #[cfg(unix)]
        if let Ok(dir_file) = File::open(&self.dir) {
            let _ = dir_file.sync_all();
        }

        // Prune superseded epoch-*.json files after the new checkpoint is durable.
        if let Ok(entries) = fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(epoch_id) = parse_epoch_file(&path) {
                    if epoch_id < state.epoch_id {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
        Ok(final_path)
    }

    /// Load and integrity-check the highest committed checkpoint, ignoring any
    /// orphaned `*.tmp` files left behind by mid-write crashes.
    pub fn load_latest(&self) -> BoltResult<Option<CheckpointState>> {
        if !self.dir.exists() {
            return Ok(None);
        }

        let mut latest: Option<(u64, PathBuf)> = None;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            if let Some(epoch_id) = parse_epoch_file(&path) {
                if latest.as_ref().is_none_or(|(cur, _)| epoch_id > *cur) {
                    latest = Some((epoch_id, path));
                }
            }
        }

        let Some((_, path)) = latest else {
            return Ok(None);
        };

        let raw = fs::read(&path)?;
        let envelope: CheckpointEnvelope = serde_json::from_slice(&raw)
            .map_err(|e| BoltError::Other(format!("checkpoint envelope decode failed: {e}")))?;
        let actual_hash = sha256_hex(envelope.payload_json.as_bytes());
        if actual_hash != envelope.payload_sha256 {
            return Err(BoltError::Other(format!(
                "checkpoint checksum mismatch in {}: expected {}, got {actual_hash}",
                path.display(),
                envelope.payload_sha256
            )));
        }

        let state: CheckpointState = serde_json::from_str(&envelope.payload_json)
            .map_err(|e| BoltError::Other(format!("checkpoint payload decode failed: {e}")))?;
        Ok(Some(state))
    }
}
