// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "streaming")]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use craton_bolt::streaming::{
    CheckpointStore, ClosedWindow, FlushReason, RecordBatchBuffer, SinkPhase, SourceOffset,
    StatefulWindowEngine, StreamRecord, StreamSourceKind, StreamingPipeline,
    TwoPhaseSinkCoordinator, WindowKind, DEFAULT_FLUSH_BYTES,
};

struct TempCheckpointDir(PathBuf);

impl TempCheckpointDir {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("streaming_test_tmp")
            .join(format!("{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp checkpoint dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempCheckpointDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rec(
    topic: &str,
    partition: u32,
    offset: u64,
    ts_ms: i64,
    key: &str,
    payload: &[u8],
) -> StreamRecord {
    StreamRecord::new(
        SourceOffset::new(topic, partition, offset),
        ts_ms,
        key,
        payload.to_vec(),
    )
}

fn collect_record_ids(windows: &[ClosedWindow]) -> Vec<(String, u32, u64)> {
    windows
        .iter()
        .flat_map(|w| w.records.iter())
        .map(|r| {
            (
                r.offset.topic_or_stream.clone(),
                r.offset.partition,
                r.offset.offset_or_seq,
            )
        })
        .collect()
}

#[test]
fn ring_buffer_flushes_on_byte_threshold_latency_and_barrier() {
    let default_buf = RecordBatchBuffer::new();
    assert_eq!(default_buf.flush_bytes(), DEFAULT_FLUSH_BYTES);
    assert_eq!(DEFAULT_FLUSH_BYTES, 64 * 1024 * 1024);

    // Byte threshold flush
    let r1 = rec("orders", 0, 1, 1_000, "k1", &[1u8; 32]);
    let r2 = rec("orders", 1, 7, 1_100, "k2", &[2u8; 32]);
    let threshold = r1.byte_size() + r2.byte_size();
    let mut buf = RecordBatchBuffer::with_limits(threshold, 5_000);
    let t0 = Instant::now();
    assert!(buf.push_at(r1, t0).is_none());
    let batch = buf.push_at(r2, t0).expect("byte threshold must flush");
    assert_eq!(batch.reason, FlushReason::ByteThreshold);
    assert_eq!(batch.records.len(), 2);
    assert_eq!(
        batch.max_offsets,
        vec![
            SourceOffset::new("orders", 0, 1),
            SourceOffset::new("orders", 1, 7)
        ]
    );
    assert!(buf.is_empty());

    // Latency budget flush
    let mut buf = RecordBatchBuffer::with_limits(1024 * 1024, 50);
    assert!(buf
        .push_at(rec("events", 0, 10, 2_000, "k", b"a"), t0)
        .is_none());
    assert!(buf.poll_flush_at(t0 + Duration::from_millis(49)).is_none());
    let lat_batch = buf
        .poll_flush_at(t0 + Duration::from_millis(50))
        .expect("latency budget must flush");
    assert_eq!(lat_batch.reason, FlushReason::LatencyBudget);
    assert_eq!(lat_batch.records.len(), 1);

    // Epoch barrier flush
    assert!(buf
        .push_at(rec("events", 2, 42, 3_000, "k", b"b"), t0)
        .is_none());
    let barrier_batch = buf.flush_on_barrier(9);
    assert_eq!(barrier_batch.reason, FlushReason::EpochBarrier(9));
    assert_eq!(barrier_batch.records.len(), 1);
    assert_eq!(
        barrier_batch.max_offsets,
        vec![SourceOffset::new("events", 2, 42)]
    );
}

#[test]
fn tumbling_windows_compact_and_drop_late_records() {
    let mut eng = StatefulWindowEngine::new(WindowKind::Tumbling { size_ms: 100 }, 20)
        .expect("valid tumbling window");

    assert!(eng.ingest(rec("t", 0, 0, 10, "a", b"v0")));
    assert!(eng.ingest(rec("t", 0, 1, 55, "a", b"v1")));
    assert!(eng.ingest(rec("t", 0, 2, 120, "a", b"v2")));
    assert_eq!(eng.active_window_count(), 2);

    // Watermark 100 with allowed_lateness 20 => cutoff 80: window [0, 100) still open.
    assert!(eng.advance_watermark(100).is_empty());
    // Event at ts=85 is within allowed lateness and accepted into [0, 100).
    assert!(eng.ingest(rec("t", 0, 3, 85, "a", b"late_ok")));
    // Event at ts=79 is behind cutoff 80 and dropped.
    assert!(!eng.ingest(rec("t", 0, 4, 79, "a", b"late_drop")));
    assert_eq!(eng.dropped_late_count(), 1);

    // Watermark 120 => cutoff 100: [0, 100) closes and compacts in place.
    let closed = eng.advance_watermark(120);
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].window.start_ms, 0);
    assert_eq!(closed[0].window.end_ms, 100);
    assert_eq!(closed[0].record_count, 3);
    assert_eq!(eng.active_window_count(), 1);
    assert_eq!(eng.compacted_window_count(), 1);
}

#[test]
fn hopping_windows_assign_overlapping_panes_and_compact() {
    let mut eng = StatefulWindowEngine::new(
        WindowKind::Hopping {
            size_ms: 100,
            slide_ms: 50,
        },
        0,
    )
    .expect("valid hopping window");

    // ts=60 falls in [0, 100) and [50, 150).
    assert!(eng.ingest(rec("t", 0, 0, 60, "k", b"x")));
    assert_eq!(eng.active_window_count(), 2);

    let closed_first = eng.advance_watermark(100);
    assert_eq!(closed_first.len(), 1);
    assert_eq!(
        (
            closed_first[0].window.start_ms,
            closed_first[0].window.end_ms
        ),
        (0, 100)
    );
    assert_eq!(eng.active_window_count(), 1);

    // ts=40 only belongs to [-50, 50) and [0, 100), both already closed.
    assert!(!eng.ingest(rec("t", 0, 1, 40, "k", b"too_late")));
    assert_eq!(eng.dropped_late_count(), 1);

    let closed_second = eng.advance_watermark(150);
    assert_eq!(closed_second.len(), 1);
    assert_eq!(
        (
            closed_second[0].window.start_ms,
            closed_second[0].window.end_ms
        ),
        (50, 150)
    );
    assert_eq!(eng.active_window_count(), 0);
    assert_eq!(eng.compacted_window_count(), 2);
}

#[test]
fn session_windows_merge_across_bridge_event_and_compact() {
    let mut eng = StatefulWindowEngine::new(WindowKind::Session { gap_ms: 50 }, 0)
        .expect("valid session window");

    // Two disjoint sessions for "u1": [10, 60] and [100, 150].
    assert!(eng.ingest(rec("s", 0, 0, 10, "u1", b"a")));
    assert!(eng.ingest(rec("s", 0, 1, 100, "u1", b"c")));
    assert_eq!(eng.active_window_count(), 2);

    // Bridge event at ts=55 ([55, 105]) overlaps both and merges into [10, 150].
    assert!(eng.ingest(rec("s", 0, 2, 55, "u1", b"b")));
    assert_eq!(eng.active_window_count(), 1);

    // Separate key stays independent.
    assert!(eng.ingest(rec("s", 0, 3, 200, "u2", b"d")));
    assert_eq!(eng.active_window_count(), 2);

    let closed = eng.advance_watermark(150);
    assert_eq!(closed.len(), 1);
    assert_eq!(closed[0].window.key, "u1");
    assert_eq!(
        (closed[0].window.start_ms, closed[0].window.end_ms),
        (10, 150)
    );
    assert_eq!(closed[0].record_count, 3);
    assert_eq!(eng.active_window_count(), 1);
}

#[test]
fn checkpoint_store_ignores_tmp_and_detects_corruption() {
    let tmp = TempCheckpointDir::new("ckpt-integrity");
    let store = CheckpointStore::new(tmp.path());
    let mut pipe = StreamingPipeline::new(
        StreamSourceKind::Redpanda,
        RecordBatchBuffer::with_limits(1024, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store.clone(),
    )
    .expect("pipeline");

    pipe.ingest(rec("rp", 0, 0, 10, "k", b"ok"));
    pipe.seal_epoch(1, 100).expect("commit epoch 1");

    // Orphaned .tmp file simulating a crash before rename must be ignored.
    fs::write(
        tmp.path().join("epoch-00000000000000000002.tmp"),
        b"{truncated",
    )
    .expect("write orphan tmp");
    let loaded = store.load_latest().expect("load latest").expect("epoch 1");
    assert_eq!(loaded.epoch_id, 1);
    assert_eq!(loaded.source_kind, StreamSourceKind::Redpanda);

    // Corrupting the committed JSON payload must fail checksum verification.
    let final_path = tmp.path().join("epoch-00000000000000000001.json");
    let tampered = fs::read_to_string(&final_path)
        .expect("read ckpt")
        .replace("Redpanda", "Kafka");
    fs::write(&final_path, tampered).expect("write tampered ckpt");
    assert!(
        store.load_latest().is_err(),
        "tampered checkpoint must fail sha256 check"
    );
}

#[test]
fn two_phase_sink_coordinator_is_idempotent() {
    let mut coord = TwoPhaseSinkCoordinator::new();
    let t1 = coord.prepare(1, Vec::new());
    assert_eq!(coord.phase(&t1), Some(SinkPhase::Prepared));
    assert!(coord.commit(&t1).is_ok());
    assert_eq!(coord.phase(&t1), Some(SinkPhase::Committed));
    assert!(coord.commit(&t1).expect("idempotent commit").is_empty());
    assert!(coord.abort(&t1).is_err(), "cannot abort committed txn");

    let t2 = coord.prepare(2, Vec::new());
    coord.abort(&t2).expect("abort prepared txn");
    assert_eq!(coord.phase(&t2), None);
    assert!(coord.commit(&t2).is_err(), "cannot commit aborted txn");
}

#[test]
fn mid_epoch_crash_recovery_has_zero_duplicates_and_zero_lost_rows() {
    let tmp = TempCheckpointDir::new("chaos-recovery");
    let store = CheckpointStore::new(tmp.path());

    // Build a deterministic 2-partition workload spanning 3 epochs.
    let mut source_records = Vec::new();
    for p in 0..2u32 {
        for i in 0..30u64 {
            let ts = (i as i64) * 10; // [0..290] across 3 tumbling windows of 100ms
            source_records.push(rec(
                "telemetry",
                p,
                i,
                ts,
                &format!("k{}", i % 3),
                &[i as u8; 16],
            ));
        }
    }
    let expected: BTreeSet<(String, u32, u64)> = source_records
        .iter()
        .map(|r| {
            (
                r.offset.topic_or_stream.clone(),
                r.offset.partition,
                r.offset.offset_or_seq,
            )
        })
        .collect();
    assert_eq!(expected.len(), 60);

    let mut sink_output: Vec<ClosedWindow> = Vec::new();

    // Phase 1: ingest epoch 1 (offsets 0..10 on each partition) and durably commit.
    let mut pipe = StreamingPipeline::new(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(128, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store.clone(),
    )
    .expect("create pipeline");

    for r in source_records
        .iter()
        .filter(|r| r.offset.offset_or_seq < 10)
    {
        pipe.ingest(r.clone());
    }
    sink_output.extend(pipe.seal_epoch(1, 100).expect("commit epoch 1"));
    assert_eq!(pipe.last_checkpoint_epoch(), Some(1));

    // Phase 2: ingest part of epoch 2 (offsets 10..17), prepare without committing,
    // leave an orphan .tmp checkpoint, and drop the pipeline (simulated hard crash).
    for r in source_records
        .iter()
        .filter(|r| (10..17).contains(&r.offset.offset_or_seq))
    {
        pipe.ingest(r.clone());
    }
    let (_uncommitted_barrier, prepared_txn) = pipe.prepare_epoch(2, 200).expect("prepare epoch 2");
    assert_eq!(
        pipe.coordinator().phase(&prepared_txn),
        Some(SinkPhase::Prepared)
    );
    fs::write(
        tmp.path().join("epoch-00000000000000000002.tmp"),
        b"partial crash write",
    )
    .expect("write crash tmp");
    drop(pipe);

    // Phase 3: recover from latest checkpoint and replay ALL records from offset 0
    // (worst-case overlapping replay), then seal epoch 2 and epoch 3.
    let mut recovered = StreamingPipeline::recover_from_latest_checkpoint(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(128, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store,
    )
    .expect("recover pipeline");
    assert_eq!(recovered.last_checkpoint_epoch(), Some(1));

    for r in &source_records {
        recovered.ingest(r.clone());
    }
    sink_output.extend(recovered.seal_epoch(2, 200).expect("commit epoch 2"));
    sink_output.extend(recovered.seal_epoch(3, 300).expect("commit epoch 3"));

    // Verify exact-once delivery: every row appears exactly once, none lost.
    let delivered = collect_record_ids(&sink_output);
    let delivered_set: BTreeSet<_> = delivered.iter().cloned().collect();
    assert_eq!(
        delivered.len(),
        expected.len(),
        "duplicate rows detected: {}",
        delivered.len()
    );
    assert_eq!(delivered_set, expected, "lost or mismatched rows detected");
    assert_eq!(recovered.windows().active_window_count(), 0);
}

#[test]
fn window_engine_handles_i64_min_and_rejects_invalid_hopping() {
    // slide_ms > size_ms must be rejected.
    assert!(
        StatefulWindowEngine::new(
            WindowKind::Hopping {
                size_ms: 50,
                slide_ms: 100,
            },
            0,
        )
        .is_err(),
        "slide_ms > size_ms must fail validation"
    );

    // Excessive pane-count ratio (size_ms / slide_ms > 1024) must be rejected.
    assert!(
        StatefulWindowEngine::new(
            WindowKind::Hopping {
                size_ms: 10_000,
                slide_ms: 1,
            },
            0,
        )
        .is_err(),
        "hopping pane ratio > 1024 must fail validation"
    );

    // i64::MIN timestamps must not panic on Tumbling or Hopping.
    let mut tumbling =
        StatefulWindowEngine::new(WindowKind::Tumbling { size_ms: 100 }, 0).expect("tumbling");
    assert!(!tumbling.ingest(rec("t", 0, 0, i64::MIN, "k", b"min")));

    let mut hopping = StatefulWindowEngine::new(
        WindowKind::Hopping {
            size_ms: 100,
            slide_ms: 50,
        },
        0,
    )
    .expect("hopping");
    assert!(!hopping.ingest(rec("t", 0, 1, i64::MIN, "k", b"min")));
}

#[test]
fn commit_epoch_preserves_closed_windows_when_checkpoint_save_fails() {
    let tmp = TempCheckpointDir::new("ckpt-save-fail");
    // Place a regular file at the checkpoint store path so create_dir_all fails.
    let blocked_dir = tmp.path().join("blocked_store");
    fs::write(&blocked_dir, b"not a directory").expect("create blocking file");

    let mut pipe = StreamingPipeline::new(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        CheckpointStore::new(&blocked_dir),
    )
    .expect("pipeline");

    pipe.ingest(rec("orders", 0, 0, 10, "k1", b"a"));
    let (barrier, txn_id) = pipe.prepare_epoch(1, 100).expect("prepare epoch 1");

    // First commit attempt fails because checkpoint_store.save fails.
    assert!(pipe.commit_epoch(&barrier, &txn_id).is_err());
    assert_eq!(pipe.coordinator().phase(&txn_id), Some(SinkPhase::Prepared));
    assert_eq!(pipe.last_checkpoint_epoch(), None);

    // Clear the blocker and retry commit_epoch: closed windows must NOT be lost.
    fs::remove_file(&blocked_dir).expect("remove blocking file");
    let committed = pipe
        .commit_epoch(&barrier, &txn_id)
        .expect("retry commit_epoch must succeed");
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].record_count, 1);
    assert_eq!(
        pipe.coordinator().phase(&txn_id),
        Some(SinkPhase::Committed)
    );
    assert_eq!(pipe.last_checkpoint_epoch(), Some(1));
}

#[test]
fn reusing_committed_epoch_id_after_recovery_errors_without_losing_state() {
    let tmp = TempCheckpointDir::new("reuse-epoch");
    let store = CheckpointStore::new(tmp.path());

    let mut pipe = StreamingPipeline::new(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store.clone(),
    )
    .expect("pipeline");
    pipe.ingest(rec("t", 0, 0, 10, "k", b"e1"));
    let closed1 = pipe.seal_epoch(1, 100).expect("commit epoch 1");
    assert_eq!(closed1.len(), 1);
    drop(pipe);

    let cp_before = store.load_latest().expect("load").expect("epoch 1");

    let mut recovered = StreamingPipeline::recover_from_latest_checkpoint(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store.clone(),
    )
    .expect("recover");

    recovered.ingest(rec("t", 0, 1, 120, "k", b"e2"));
    assert!(
        recovered.prepare_epoch(1, 200).is_err(),
        "reusing committed epoch_id must return Err"
    );

    // Checkpoint on disk must be untouched, and buffered record for epoch 2 must still deliver.
    assert_eq!(
        store.load_latest().expect("load").expect("epoch 1"),
        cp_before
    );
    let closed2 = recovered.seal_epoch(2, 200).expect("commit epoch 2");
    assert_eq!(closed2.len(), 1);
    assert_eq!(closed2[0].record_count, 1);
    assert_eq!(closed2[0].records[0].offset.offset_or_seq, 1);
}

#[test]
fn interleaved_ingest_between_prepare_and_commit_does_not_duplicate_on_recovery() {
    let tmp = TempCheckpointDir::new("interleaved-ingest");
    let store = CheckpointStore::new(tmp.path());

    // Tiny flush threshold (1 byte) so every ingest flushes immediately into windows.
    let mut pipe = StreamingPipeline::new(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store.clone(),
    )
    .expect("pipeline");

    let r0 = rec("t", 0, 0, 10, "k", b"first");
    let r1 = rec("t", 0, 1, 60, "k", b"interleaved");

    pipe.ingest(r0.clone());
    let (barrier, txn_id) = pipe.prepare_epoch(1, 50).expect("prepare epoch 1");

    // Interleave an ingest after prepare_epoch and before commit_epoch.
    pipe.ingest(r1.clone());

    // Mismatched txn_id must be rejected.
    assert!(pipe.commit_epoch(&barrier, "epoch-999").is_err());

    // Commit epoch 1, then simulate crash and recover.
    assert!(pipe
        .commit_epoch(&barrier, &txn_id)
        .expect("commit epoch 1")
        .is_empty());
    drop(pipe);

    let mut recovered = StreamingPipeline::recover_from_latest_checkpoint(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1, 1000),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store,
    )
    .expect("recover");

    // Replay both records from offset 0: r0 is deduped, r1 is applied once.
    recovered.ingest(r0);
    recovered.ingest(r1);
    let closed = recovered.seal_epoch(2, 100).expect("commit epoch 2");
    assert_eq!(closed.len(), 1);
    assert_eq!(
        closed[0].record_count, 2,
        "interleaved row must not duplicate"
    );
    assert_eq!(
        collect_record_ids(&closed),
        vec![("t".to_string(), 0, 0), ("t".to_string(), 0, 1)]
    );
}

#[test]
fn hopping_and_session_windows_checkpoint_and_recover() {
    // Hopping checkpoint + recovery
    let tmp_hop = TempCheckpointDir::new("hop-recovery");
    let store_hop = CheckpointStore::new(tmp_hop.path());
    let hop_kind = WindowKind::Hopping {
        size_ms: 100,
        slide_ms: 50,
    };

    let mut hop_pipe = StreamingPipeline::new(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024, 1000),
        hop_kind,
        0,
        store_hop.clone(),
    )
    .expect("hop pipeline");
    hop_pipe.ingest(rec("h", 0, 0, 60, "k", b"v0")); // panes [0, 100) and [50, 150)
    let c1 = hop_pipe.seal_epoch(1, 100).expect("hop epoch 1");
    assert_eq!(c1.len(), 1);
    assert_eq!((c1[0].window.start_ms, c1[0].window.end_ms), (0, 100));
    drop(hop_pipe);

    let mut hop_rec = StreamingPipeline::recover_from_latest_checkpoint(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024, 1000),
        hop_kind,
        0,
        store_hop,
    )
    .expect("recover hop");
    hop_rec.ingest(rec("h", 0, 1, 110, "k", b"v1")); // panes [50, 150) and [100, 200)
    let c2 = hop_rec.seal_epoch(2, 150).expect("hop epoch 2");
    assert_eq!(c2.len(), 1);
    assert_eq!((c2[0].window.start_ms, c2[0].window.end_ms), (50, 150));
    assert_eq!(c2[0].record_count, 2);

    // Session checkpoint + recovery with post-recovery bridge event
    let tmp_sess = TempCheckpointDir::new("sess-recovery");
    let store_sess = CheckpointStore::new(tmp_sess.path());
    let sess_kind = WindowKind::Session { gap_ms: 50 };

    let mut sess_pipe = StreamingPipeline::new(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024, 1000),
        sess_kind,
        0,
        store_sess.clone(),
    )
    .expect("session pipeline");
    sess_pipe.ingest(rec("s", 0, 0, 10, "u1", b"a"));
    sess_pipe.ingest(rec("s", 0, 1, 100, "u1", b"c"));
    assert!(sess_pipe
        .seal_epoch(1, 50)
        .expect("sess epoch 1")
        .is_empty());
    drop(sess_pipe);

    let mut sess_rec = StreamingPipeline::recover_from_latest_checkpoint(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024, 1000),
        sess_kind,
        0,
        store_sess,
    )
    .expect("recover session");
    sess_rec.ingest(rec("s", 0, 2, 55, "u1", b"bridge"));
    let closed_sess = sess_rec.seal_epoch(2, 150).expect("sess epoch 2");
    assert_eq!(closed_sess.len(), 1);
    assert_eq!(
        (closed_sess[0].window.start_ms, closed_sess[0].window.end_ms),
        (10, 150)
    );
    assert_eq!(closed_sess[0].record_count, 3);
}

#[test]
fn recover_from_empty_dir_and_prune_superseded_checkpoints() {
    let tmp = TempCheckpointDir::new("empty-and-prune");
    let store = CheckpointStore::new(tmp.path());

    // Recovering from an empty checkpoint directory initializes a clean pipeline.
    let mut pipe = StreamingPipeline::recover_from_latest_checkpoint(
        StreamSourceKind::Kafka,
        RecordBatchBuffer::with_limits(1024 * 1024, 0),
        WindowKind::Tumbling { size_ms: 100 },
        0,
        store,
    )
    .expect("recover empty");
    assert_eq!(pipe.last_checkpoint_epoch(), None);
    assert_eq!(pipe.windows().active_window_count(), 0);

    // poll_flush works on an idle pipeline with elapsed latency budget.
    pipe.ingest(rec("p", 0, 0, 10, "k", b"a"));
    let _ = pipe.poll_flush();

    // Sealing epochs 1, 2, 3 must prune superseded epoch-*.json files.
    pipe.seal_epoch(1, 100).expect("epoch 1");
    pipe.ingest(rec("p", 0, 1, 110, "k", b"b"));
    pipe.seal_epoch(2, 200).expect("epoch 2");
    pipe.ingest(rec("p", 0, 2, 210, "k", b"c"));
    pipe.seal_epoch(3, 300).expect("epoch 3");

    let json_files: Vec<String> = fs::read_dir(tmp.path())
        .expect("read dir")
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| name.ends_with(".json"))
        .collect();
    assert_eq!(json_files, vec!["epoch-00000000000000000003.json"]);
}
