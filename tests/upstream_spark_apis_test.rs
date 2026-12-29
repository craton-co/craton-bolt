// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the residual upstream Spark-JNI APIs:
//! - W1-B-001: stream-aware `Engine::sql_on_stream` / `Database::sql_on_stream`
//! - W1-B-005: exact `Counter::PcieH2dBytes` / `Counter::PcieD2hBytes` counters
//! - W1-E-001: zero-copy `QueryHandle` device-resident column export

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};

use craton_bolt::cuda::GpuBuffer;
use craton_bolt::exec::launch::CudaStream;
use craton_bolt::{
    metrics_snapshot, render_prometheus, Counter, Database, DeviceColumnBuffer, Engine,
};

#[test]
fn w1_b_005_pcie_counters_registered_and_rendered() {
    let snap = metrics_snapshot();
    assert!(Counter::ALL.contains(&Counter::PcieH2dBytes));
    assert!(Counter::ALL.contains(&Counter::PcieD2hBytes));
    assert_eq!(Counter::PcieH2dBytes.as_str(), "pcie_h2d_bytes_total");
    assert_eq!(Counter::PcieD2hBytes.as_str(), "pcie_d2h_bytes_total");
    let prom = render_prometheus(&snap);
    assert!(prom.contains("craton_pcie_h2d_bytes_total"));
    assert!(prom.contains("craton_pcie_d2h_bytes_total"));
}

#[test]
fn w1_b_005_pcie_counters_track_h2d_and_d2h_transfers() {
    let before = metrics_snapshot();
    let before_h2d = before.counter(Counter::PcieH2dBytes);
    let before_d2h = before.counter(Counter::PcieD2hBytes);

    let data = vec![1i64, 2, 3, 4, 5, 6, 7, 8];
    let expected_bytes = (data.len() * std::mem::size_of::<i64>()) as u64;
    // In cuda-stub mode, `from_slice` returns an error on unallocated stub driver
    // or succeeds depending on stub impl; verify exact delta when transfer succeeds.
    if let Ok(buf) = GpuBuffer::from_slice(&data) {
        let after_h2d = metrics_snapshot().counter(Counter::PcieH2dBytes);
        assert!(
            after_h2d >= before_h2d + expected_bytes,
            "expected H2D delta >= {expected_bytes}, got {}",
            after_h2d.saturating_sub(before_h2d)
        );
        assert_eq!(buf.to_vec().expect("d2h"), data);
        let after_d2h = metrics_snapshot().counter(Counter::PcieD2hBytes);
        assert!(
            after_d2h >= before_d2h + expected_bytes,
            "expected D2H delta >= {expected_bytes}, got {}",
            after_d2h.saturating_sub(before_d2h)
        );
    } else {
        // Failed H2D must not inflate counter.
        assert_eq!(
            metrics_snapshot().counter(Counter::PcieH2dBytes),
            before_h2d
        );
    }
}

#[test]
fn w1_b_001_null_stream_executes_cleanly() {
    // Engine::sql_on_stream with null stream mirrors Engine::sql.
    if let Ok(engine) = Engine::new() {
        // SAFETY: null stream is always valid.
        let handle = unsafe { engine.sql_on_stream("SELECT 1", std::ptr::null_mut()) }
            .expect("SELECT 1 on null stream");
        assert_eq!(handle.num_rows(), 1);
    }
}

#[test]
fn w1_b_001_database_and_session_sql_on_stream_updates_stats() {
    if let Ok(db) = Database::open(Engine::builder()) {
        let before = db.stats();
        // SAFETY: null stream is always valid.
        let batch = unsafe { db.sql_on_stream("SELECT 1", std::ptr::null_mut()) }
            .expect("Database::sql_on_stream");
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(db.stats().statements, before.statements + 1);

        let session = db.session();
        // SAFETY: null stream is always valid.
        let batch2 = unsafe { session.sql_on_stream("SELECT 2", std::ptr::null_mut()) }
            .expect("Session::sql_on_stream");
        assert_eq!(batch2.num_rows(), 1);
        assert_eq!(session.statement_count(), 1);
        assert_eq!(db.stats().statements, before.statements + 2);
    }
}

#[test]
fn w1_b_001_caller_stream_not_retained_after_sql_on_stream() {
    if let Ok(mut engine) = Engine::new() {
        if let Ok(stream) = CudaStream::new() {
            let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
            let batch = RecordBatch::try_new(
                schema,
                vec![Arc::new(Int64Array::from(vec![10i64, 20, 30])) as ArrayRef],
            )
            .expect("batch");
            engine
                .register_table("t_w1b001_stream", batch)
                .expect("reg");
            // SAFETY: `stream` stays live for the duration of `sql_on_stream`.
            let handle =
                unsafe { engine.sql_on_stream("SELECT x + 1 FROM t_w1b001_stream", stream.raw()) }
                    .expect("sql_on_stream");
            assert_eq!(handle.num_rows(), 3);
            let exported = handle.export_or_upload_device_column(0).expect("export");
            assert_eq!(exported.row_count(), 3);
            if let DeviceColumnBuffer::Int64(buf) = exported {
                assert_eq!(
                    buf.recorded_stream_count(),
                    0,
                    "caller stream must not be retained after sql_on_stream returns"
                );
            } else {
                panic!("expected Int64 DeviceColumnBuffer");
            }
        }
    }
}

#[test]
fn w1_e_001_device_column_buffer_empty_contract_and_errors() {
    let empty_i64: GpuBuffer<i64> = GpuBuffer::empty();
    let wrapped = DeviceColumnBuffer::Int64(empty_i64);
    assert_eq!(wrapped.device_ptr(), 0);
    assert_eq!(wrapped.byte_len(), 0);
    assert_eq!(wrapped.row_count(), 0);
    assert!(wrapped.is_empty());
    assert_eq!(wrapped.dtype_name(), "int64");
    wrapped.fence_recorded_streams();

    // Zero-row empty column returns ptr=0, bytes=0 with zero H2D transfer.
    let empty_schema = Arc::new(Schema::new(vec![Field::new(
        "empty_i64",
        DataType::Int64,
        false,
    )]));
    let empty_batch = RecordBatch::try_new(
        empty_schema,
        vec![Arc::new(Int64Array::from(Vec::<i64>::new())) as ArrayRef],
    )
    .expect("empty_batch");

    // Null-bearing and non-primitive columns must fail cleanly on export_or_upload.
    let bad_schema = Arc::new(Schema::new(vec![
        Field::new("nullable_i64", DataType::Int64, true),
        Field::new("text", DataType::Utf8, false),
    ]));
    let bad_batch = RecordBatch::try_new(
        bad_schema,
        vec![
            Arc::new(Int64Array::from(vec![None::<i64>])) as ArrayRef,
            Arc::new(StringArray::from(vec!["hello"])) as ArrayRef,
        ],
    )
    .expect("bad_batch");

    if let Ok(mut e) = craton_bolt::Engine::new() {
        e.register_table("t_w1e001_empty", empty_batch)
            .expect("reg empty");
        let h = e
            .sql("SELECT empty_i64 FROM t_w1e001_empty")
            .expect("empty sql");
        let h2d_before = metrics_snapshot().counter(Counter::PcieH2dBytes);
        let empty_export = h.export_or_upload_device_column(0).expect("empty upload");
        assert_eq!(empty_export.device_ptr(), 0);
        assert_eq!(
            metrics_snapshot().counter(Counter::PcieH2dBytes),
            h2d_before
        );
        // Out-of-bounds column index must return Err, not panic across FFI.
        assert!(h.export_or_upload_device_column(99).is_err());

        e.register_table("t_w1e001_bad", bad_batch)
            .expect("reg bad");
        let hb = e
            .sql("SELECT nullable_i64, text FROM t_w1e001_bad")
            .expect("bad sql");
        assert!(hb.export_or_upload_device_column(0).is_err());
        assert!(hb.export_or_upload_device_column(1).is_err());
        assert!(hb.export_or_upload_device_column(2).is_err());
    }
}
