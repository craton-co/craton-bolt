// SPDX-License-Identifier: Apache-2.0

//! Concurrency and VRAM pressure stress tests across 8 simultaneous worker threads.
//! Exercises `BoltExecutorRuntime`, `StreamPool`, `VramSemaphore` chunking, and
//! (when a CUDA GPU is present) concurrent `execute_plan` calls.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use craton_bolt::plan::ExecutionTier;
use craton_spark_jni::arrow_ffi::estimate_batch_bytes;
use craton_spark_jni::engine::{
    active_runtime, estimate_pcie_transfer_bytes, execute_plan, execute_with_vram_control,
    init_executor, shutdown_executor, ExecutionStats, MIN_VRAM_CHUNK_ROWS,
};
use parking_lot::Mutex;

static STRESS_LOCK: Mutex<()> = Mutex::new(());

fn make_int_batch(rows: usize, base: i32) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
    let values: Vec<i32> = (0..rows).map(|i| base + (i as i32)).collect();
    RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(values))]).unwrap()
}

#[test]
fn eight_concurrent_threads_chunk_under_tight_vram_semaphore() {
    let _g = STRESS_LOCK.lock();
    shutdown_executor();

    // Configure a tight VRAM limit (256 KiB) so 70k-row Int32 batches (~280 KiB,
    // 2x requirement ~560 KiB) trigger stateless Filter/Project VRAM chunking.
    let res = init_executor(0, 256 * 1024, 0.65, None, false, true);
    if let Err(err) = res {
        if !cfg!(feature = "cuda-stub") {
            eprintln!("skipping stress test (CUDA unavailable): {err}");
            return;
        }
        panic!("stub init_executor failed: {err}");
    }

    let rt = active_runtime().expect("runtime active");
    let rows_per_thread = MIN_VRAM_CHUNK_ROWS * 4 + 1024;
    let total_chunks_seen = Arc::new(AtomicUsize::new(0));
    let stateless_plan = r#"{
      "kind": "Filter",
      "input": {"kind": "Scan"},
      "predicate": "x >= 0"
    }"#;

    let mut handles = Vec::with_capacity(8);
    for tid in 0..8 {
        let rt_cloned = Arc::clone(&rt);
        let chunks_ctr = Arc::clone(&total_chunks_seen);
        handles.push(thread::spawn(move || {
            let input = make_int_batch(rows_per_thread, tid * 100_000);
            assert!(estimate_batch_bytes(&input) * 2 > 256 * 1024);

            let (out, stats) =
                execute_with_vram_control(&rt_cloned, input, stateless_plan, |slice| {
                    chunks_ctr.fetch_add(1, Ordering::Relaxed);
                    let n = slice.num_rows() as i64;
                    Ok((
                        slice,
                        ExecutionStats {
                            rows_in: n,
                            rows_out: n,
                            ..Default::default()
                        },
                    ))
                })
                .expect("chunked execution succeeds");

            assert_eq!(out.num_rows(), rows_per_thread);
            assert_eq!(stats.rows_in, rows_per_thread as i64);
            assert_eq!(stats.rows_out, rows_per_thread as i64);
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    // Each of the 8 threads must have been split into >= 4 slices under 256 KiB VRAM cap.
    assert!(total_chunks_seen.load(Ordering::Relaxed) >= 8 * 4);
    assert_eq!(rt.vram_stats().0, 0, "all VRAM leases released cleanly");
    shutdown_executor();
}

#[test]
fn eight_concurrent_threads_execute_real_bolt_queries_when_gpu_available() {
    let _g = STRESS_LOCK.lock();
    shutdown_executor();

    if cfg!(feature = "cuda-stub") {
        eprintln!("skipping real GPU concurrency test under cuda-stub");
        return;
    }
    if let Err(err) = init_executor(0, 256 * 1024 * 1024, 0.65, None, false, true) {
        eprintln!("skipping real GPU concurrency test (CUDA unavailable: {err})");
        return;
    }

    let mut handles = Vec::with_capacity(8);
    for tid in 0..8 {
        handles.push(thread::spawn(move || {
            let batch = make_int_batch(20_000, tid * 100);
            let (out, stats) = execute_plan(
                batch,
                "SELECT x + 1 AS y FROM __input_0 WHERE x >= 0",
                None,
                &[],
            )
            .expect("concurrent execute_plan succeeds");
            assert_eq!(out.num_rows(), 20_000);
            assert_eq!(stats.rows_in, 20_000);
            assert_eq!(stats.rows_out, 20_000);
        }));
    }

    for h in handles {
        h.join().expect("GPU worker thread panicked");
    }

    let rt = active_runtime().expect("runtime active");
    assert_eq!(rt.vram_stats().0, 0);
    shutdown_executor();
}

#[test]
fn stateful_vram_pressure_records_fallback_and_pcie_zeros_on_host_fallback() {
    let _g = STRESS_LOCK.lock();
    shutdown_executor();

    // W1-B-005: Host tier and runtime host fallback report 0 PCIe transfer bytes.
    assert_eq!(
        estimate_pcie_transfer_bytes(ExecutionTier::Gpu, 0, 1024, 512),
        1536
    );
    assert_eq!(
        estimate_pcie_transfer_bytes(ExecutionTier::Hybrid, 1, 1024, 512),
        0
    );
    assert_eq!(
        estimate_pcie_transfer_bytes(ExecutionTier::Host, 0, 1024, 512),
        0
    );

    // W1-B-003: Stateful query larger than VRAM cap increments host_fallback_count cleanly.
    if let Err(err) = init_executor(0, 1024, 0.65, None, false, true) {
        if !cfg!(feature = "cuda-stub") {
            eprintln!("skipping VRAM fallback test (CUDA unavailable): {err}");
            return;
        }
        panic!("stub init_executor failed: {err}");
    }
    let rt = active_runtime().expect("runtime active");
    let input = make_int_batch(2048, 0);
    let expected_req = (estimate_batch_bytes(&input) as u64) * 2;
    let (_, stats) = execute_with_vram_control(
        &rt,
        input,
        "SELECT x, COUNT(*) FROM __input_0 GROUP BY x",
        |slice| {
            let n = slice.num_rows() as i64;
            Ok((
                slice,
                ExecutionStats {
                    rows_in: n,
                    rows_out: n,
                    ..Default::default()
                },
            ))
        },
    )
    .expect("stateful fallback succeeds");
    assert_eq!(stats.host_fallback_count, 1);
    assert_eq!(stats.vram_pressure_fallbacks, 1);
    assert_eq!(stats.unreserved_fallback_bytes, expected_req as i64);
    let detailed = rt.detailed_vram_stats();
    assert_eq!(detailed.reserved_bytes, 0);
    assert_eq!(detailed.vram_pressure_fallbacks, 1);
    assert_eq!(detailed.unreserved_fallback_bytes, expected_req);
    shutdown_executor();
}
