// SPDX-License-Identifier: AGPL-3.0-only
//! Integration tests for transient streaming execution, projected H2D uploads,
//! pinned async H2D transfers, and parallel H2D preparation outside `Database::with_engine`.

use std::sync::Arc;

use arrow_array::{Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use craton_bolt::exec::gpu_table::GpuTable;
use craton_bolt::Engine;

static ENGINE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn projected_upload_uploads_only_requested_columns() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _engine = Engine::new().expect("Engine::new");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", ArrowDataType::Int32, false),
        ArrowField::new("b", ArrowDataType::Int64, false),
        ArrowField::new("c", ArrowDataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
            Arc::new(Float64Array::from(vec![1.5, 2.5, 3.5])),
        ],
    )
    .unwrap();

    let gt = GpuTable::from_record_batch_projected(&batch, &["c", "a", "__idx_ignored"])
        .expect("projected upload");
    assert_eq!(gt.n_rows, 3);
    assert_eq!(gt.columns.len(), 2);
    assert_eq!(gt.columns[0].name, "a");
    assert_eq!(gt.columns[1].name, "c");
    assert!(gt.column("b").is_none());

    // Empty projection (e.g., COUNT(*)) still preserves n_rows.
    let empty_gt = GpuTable::from_record_batch_projected(&batch, &[]).expect("empty proj");
    assert_eq!(empty_gt.n_rows, 3);
    assert!(empty_gt.columns.is_empty());
}

fn make_wide_sales_batch(offset: i32, rows: usize) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
        ArrowField::new("unused_i64", ArrowDataType::Int64, false),
        ArrowField::new("unused_f64", ArrowDataType::Float64, false),
        ArrowField::new("unused_i32", ArrowDataType::Int32, false),
    ]));
    let region: Vec<i32> = (0..rows).map(|i| (i as i32 + offset) % 4).collect();
    let price: Vec<f64> = (0..rows).map(|i| (i as f64) + 1.0).collect();
    let u1: Vec<i64> = vec![42; rows];
    let u2: Vec<f64> = vec![99.5; rows];
    let u3: Vec<i32> = vec![7; rows];
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(region)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Int64Array::from(u1)),
            Arc::new(Float64Array::from(u2)),
            Arc::new(Int32Array::from(u3)),
        ],
    )
    .unwrap()
}

#[test]
fn transient_sql_on_batch_executes_and_preserves_permanent_tables() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let perm_batch = make_wide_sales_batch(0, 10);
    engine.register_table("perm", perm_batch).expect("register perm");
    let perm_before = engine
        .sql("SELECT SUM(price) FROM perm WHERE region_id = 1")
        .expect("perm sql")
        .into_record_batch();

    let sql = "SELECT region_id, SUM(price) AS total FROM __input_0 WHERE region_id < 3 GROUP BY region_id ORDER BY region_id";
    let b1 = make_wide_sales_batch(0, 100);
    let b2 = make_wide_sales_batch(1, 100);

    let r1 = engine
        .sql_on_batch("__input_0", b1, sql)
        .expect("batch 1")
        .into_record_batch();
    let r2 = engine
        .sql_on_batch("__input_0", b2, sql)
        .expect("batch 2")
        .into_record_batch();

    assert_eq!(r1.num_rows(), 3);
    assert_eq!(r2.num_rows(), 3);

    // Permanent table and its cached plan remain intact.
    let perm_after = engine
        .sql("SELECT SUM(price) FROM perm WHERE region_id = 1")
        .expect("perm sql after")
        .into_record_batch();
    assert_eq!(perm_before, perm_after);
}

#[test]
fn parallel_h2d_prep_outside_database_with_engine() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let db = craton_bolt::Database::open(Engine::builder()).expect("Database::open");
    let sample = make_wide_sales_batch(0, 64);
    let sql = "SELECT SUM(price) AS total FROM __input_0 WHERE region_id < 2";

    let plan = db
        .prepare_transient_sql("__input_0", sample.schema(), sql)
        .expect("prepare_transient_sql");
    assert_eq!(
        plan.required_columns(),
        &["price".to_string(), "region_id".to_string()]
    );

    let mut handles = Vec::new();
    for tid in 0..4 {
        let db_c = db.clone();
        let plan_c = plan.clone();
        handles.push(std::thread::spawn(move || {
            let batch = make_wide_sales_batch(tid, 128);
            // H2D upload happens in parallel outside `db.with_engine`.
            let gpu_table = plan_c.upload_batch(&batch).expect("parallel upload_batch");
            assert_eq!(gpu_table.columns.len(), 2);
            let out = db_c
                .execute_transient(plan_c, batch, gpu_table)
                .expect("execute_transient")
                .into_record_batch();
            assert_eq!(out.num_rows(), 1);
            let sum = out
                .column(0)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(0);
            assert!(sum > 0.0);
        }));
    }
    for h in handles {
        h.join().expect("worker thread");
    }
    db.close();
}

#[test]
fn transient_batch_can_join_with_permanent_broadcast_table() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let dim_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, false),
        ArrowField::new("weight", ArrowDataType::Int64, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        dim_schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    engine
        .register_table("dim_region", dim_batch)
        .expect("register dim");

    let fact = make_wide_sales_batch(0, 12);
    let sql = "SELECT f.region_id, d.weight FROM __input_0 f JOIN dim_region d ON f.region_id = d.region_id";
    let out = engine
        .sql_on_batch("__input_0", fact, sql)
        .expect("join transient with permanent")
        .into_record_batch();
    assert_eq!(out.num_rows(), 9); // region_id in {0,1,2} -> 9 of 12 rows
}

#[test]
fn staged_async_upload_overlaps_h2d_and_kernel_on_same_stream() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let db = craton_bolt::Database::open(Engine::builder()).expect("Database::open");
    let sample = make_wide_sales_batch(0, 64);
    let sql = "SELECT region_id, SUM(price) AS total FROM __input_0 WHERE region_id < 3 GROUP BY region_id ORDER BY region_id";

    let plan = db
        .prepare_transient_sql("__input_0", sample.schema(), sql)
        .expect("prepare_transient_sql");

    let mut handles = Vec::new();
    for tid in 0..4 {
        let db_c = db.clone();
        let plan_c = plan.clone();
        handles.push(std::thread::spawn(move || {
            let batch = make_wide_sales_batch(tid, 5000);
            // Enqueues async H2D on a pooled stream and returns immediately without syncing.
            let staged = plan_c.upload_batch_async(&batch).expect("upload_batch_async");
            assert_eq!(staged.n_rows(), 5000);
            assert_eq!(staged.num_columns(), 2);
            let out = db_c
                .execute_transient_staged(plan_c, batch, staged)
                .expect("execute_transient_staged")
                .into_record_batch();
            assert_eq!(out.num_rows(), 3);
        }));
    }
    for h in handles {
        h.join().expect("worker thread");
    }
    db.close();
}
