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
#[ignore = "gpu: transient streaming"]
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
#[ignore = "gpu: transient streaming"]
fn transient_sql_on_batch_executes_and_preserves_permanent_tables() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let perm_batch = make_wide_sales_batch(0, 10);
    engine
        .register_table("perm", perm_batch)
        .expect("register perm");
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
#[ignore = "gpu: transient streaming"]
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
    assert_eq!(db.stats().statements, 4);
    assert_eq!(db.stats().failed, 0);
    db.close();
}

#[test]
#[ignore = "gpu: transient streaming"]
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
#[ignore = "gpu: transient streaming"]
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
            let staged = plan_c
                .upload_batch_async(&batch)
                .expect("upload_batch_async");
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
    assert_eq!(db.stats().statements, 4);
    assert_eq!(db.stats().failed, 0);
    db.close();
}

#[test]
#[ignore = "gpu: transient streaming"]
fn nullable_schema_zero_nulls_and_actual_nulls() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, true),
        ArrowField::new("price", ArrowDataType::Float64, true),
        ArrowField::new("unused", ArrowDataType::Int64, true),
    ]));

    // Batch 1: nullable schema, zero actual nulls (takes fast non-null plan).
    let b_no_nulls = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(1)])),
            Arc::new(Float64Array::from(vec![Some(10.0), Some(20.0), Some(30.0)])),
            Arc::new(Int64Array::from(vec![Some(0), Some(0), Some(0)])),
        ],
    )
    .unwrap();

    // Batch 2: same schema, actual nulls present (takes nullable plan).
    let b_with_nulls = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), None, Some(1)])),
            Arc::new(Float64Array::from(vec![Some(10.0), Some(20.0), None])),
            Arc::new(Int64Array::from(vec![Some(0), None, Some(0)])),
        ],
    )
    .unwrap();

    let sql = "SELECT SUM(price) AS total FROM __input_0 WHERE region_id = 1";
    let r1 = engine
        .sql_on_batch("__input_0", b_no_nulls.clone(), sql)
        .expect("zero-nulls batch")
        .into_record_batch();
    let sum1 = r1
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert!((sum1 - 40.0).abs() < 1e-9);

    let r2 = engine
        .sql_on_batch("__input_0", b_with_nulls.clone(), sql)
        .expect("null-bearing batch")
        .into_record_batch();
    let sum2 = r2
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert!((sum2 - 10.0).abs() < 1e-9);

    // IS NULL predicate works on both zero-null and null-bearing batches.
    let sql_is_null = "SELECT COUNT(region_id) FROM __input_0 WHERE price IS NOT NULL";
    let r3 = engine
        .sql_on_batch("__input_0", b_no_nulls, sql_is_null)
        .expect("IS NOT NULL on zero-null batch")
        .into_record_batch();
    assert_eq!(
        r3.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        3
    );
    let r4 = engine
        .sql_on_batch("__input_0", b_with_nulls, sql_is_null)
        .expect("IS NOT NULL on null-bearing batch")
        .into_record_batch();
    assert_eq!(
        r4.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        1
    );
}

#[test]
#[ignore = "gpu: transient streaming"]
fn transient_utf8_and_decimal128_columns() {
    use arrow_array::{Decimal128Array, StringArray};
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("city", ArrowDataType::Utf8, false),
        ArrowField::new("amount", ArrowDataType::Decimal128(10, 2), false),
        ArrowField::new("unused", ArrowDataType::Int32, false),
    ]));
    let dec = Decimal128Array::from(vec![10_000_i128, 25_050_i128, 5_000_i128])
        .with_precision_and_scale(10, 2)
        .unwrap();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["nyc", "sfo", "nyc"])),
            Arc::new(dec),
            Arc::new(Int32Array::from(vec![1, 2, 3])),
        ],
    )
    .unwrap();

    let out = engine
        .sql_on_batch(
            "__input_0",
            batch,
            "SELECT city, SUM(amount) AS total FROM __input_0 GROUP BY city ORDER BY city",
        )
        .expect("utf8 + decimal128 sql_on_batch")
        .into_record_batch();
    assert_eq!(out.num_rows(), 2);
}

#[test]
#[ignore = "gpu: transient streaming"]
fn dropping_staged_gpu_table_without_execution_is_safe() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let db = craton_bolt::Database::open(Engine::builder()).expect("Database::open");
    let sample = make_wide_sales_batch(0, 4096);
    let sql = "SELECT SUM(price) FROM __input_0 WHERE region_id < 2";
    let plan = db
        .prepare_transient_sql("__input_0", sample.schema(), sql)
        .expect("prepare");

    // Stage and immediately drop across threads without executing.
    std::thread::scope(|s| {
        for tid in 0..4 {
            let plan_c = plan.clone();
            s.spawn(move || {
                let b = make_wide_sales_batch(tid, 5000);
                let staged = plan_c.upload_batch_async(&b).expect("upload_batch_async");
                drop(staged);
            });
        }
    });

    // Subsequent execution on the same Database still succeeds cleanly.
    let staged = plan
        .upload_batch_async(&sample)
        .expect("upload after drops");
    let out = db
        .execute_transient_staged(plan, sample, staged)
        .expect("execute after drops")
        .into_record_batch();
    assert_eq!(out.num_rows(), 1);
    db.close();
}

#[test]
#[ignore = "gpu: transient streaming"]
fn standard_semantics_overflow_check_runs_per_batch() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::builder()
        .sql_semantics(craton_bolt::SqlSemantics::Standard)
        .build()
        .expect("Engine::builder(Standard)");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", ArrowDataType::Int64, false),
        ArrowField::new("b", ArrowDataType::Int64, false),
    ]));
    let sql = "SELECT a + b AS s FROM __input_0";

    // Preparing against the schema must not fail just because `__input_0` is not registered.
    let plan = engine
        .prepare_transient_sql("__input_0", schema.clone(), sql)
        .expect("prepare_transient_sql under Standard semantics");

    // Safe batch succeeds.
    let ok_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![10i64, 20])),
            Arc::new(Int64Array::from(vec![1i64, 2])),
        ],
    )
    .unwrap();
    let ok_staged = plan.upload_batch_async(&ok_batch).unwrap();
    let ok_out = engine
        .execute_prepared_transient_staged(&plan, ok_batch, ok_staged)
        .expect("safe batch must succeed")
        .into_record_batch();
    assert_eq!(
        ok_out
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[11, 22]
    );

    // Overflowing batch must return an Out of Range Error.
    let ovf_batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![i64::MAX])),
            Arc::new(Int64Array::from(vec![1i64])),
        ],
    )
    .unwrap();
    let ovf_staged = plan.upload_batch_async(&ovf_batch).unwrap();
    let err = engine
        .execute_prepared_transient_staged(&plan, ovf_batch, ovf_staged)
        .expect_err("overflowing batch must fail under Standard semantics");
    assert!(
        err.to_string().contains("Out of Range") || err.to_string().contains("overflow"),
        "unexpected error: {err}"
    );
}

#[test]
#[ignore = "gpu: transient streaming"]
fn permanent_table_mutation_invalidates_transient_subquery_plan() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let ref_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        ArrowDataType::Int32,
        false,
    )]));
    let ref_v1 = RecordBatch::try_new(
        ref_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0]))],
    )
    .unwrap();
    engine.register_table("active_regions", ref_v1).unwrap();

    let batch = make_wide_sales_batch(0, 12); // region_id cycles 0,1,2,3 -> 3 rows per region
    let sql =
        "SELECT COUNT(region_id) FROM __input_0 WHERE region_id IN (SELECT id FROM active_regions)";

    let r1 = engine
        .sql_on_batch("__input_0", batch.clone(), sql)
        .expect("first run")
        .into_record_batch();
    assert_eq!(
        r1.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        3
    );

    // Mutate permanent table with identical schema (bumps data_epoch, not schema_version).
    let ref_v2 =
        RecordBatch::try_new(ref_schema, vec![Arc::new(Int32Array::from(vec![0, 1]))]).unwrap();
    engine.replace_table("active_regions", ref_v2).unwrap();

    let r2 = engine
        .sql_on_batch("__input_0", batch, sql)
        .expect("second run after permanent table update")
        .into_record_batch();
    assert_eq!(
        r2.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        6
    );
}

#[test]
#[ignore = "gpu: transient streaming"]
fn sql_on_batch_errors_and_unsupported_fallback_preserve_permanent_table() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let perm = make_wide_sales_batch(0, 8);
    engine.register_table("perm", perm.clone()).unwrap();

    // Syntax error on same name must fail without deleting permanent table `perm`.
    let syntax_err = engine.sql_on_batch("perm", make_wide_sales_batch(1, 4), "SELEC BROKEN");
    assert!(syntax_err.is_err());

    // Unsupported shape (DISTINCT ON) on same name must refuse fallback rather than wiping `perm`.
    let fallback_err = engine.sql_on_batch(
        "perm",
        make_wide_sales_batch(1, 4),
        "SELECT DISTINCT ON (region_id) region_id, price FROM perm ORDER BY region_id, price",
    );
    assert!(fallback_err.is_err());

    // Permanent table `perm` is still intact with all 8 rows.
    let count = engine
        .sql("SELECT COUNT(region_id) FROM perm")
        .expect("perm still registered")
        .into_record_batch();
    assert_eq!(
        count
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        8
    );
}

#[test]
#[ignore = "gpu: transient streaming"]
fn execute_prepared_transient_rejects_schema_mismatch() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let b1 = make_wide_sales_batch(0, 8);
    let plan = engine
        .prepare_transient_sql("__input_0", b1.schema(), "SELECT SUM(price) FROM __input_0")
        .unwrap();
    let gpu = plan.upload_batch(&b1).unwrap();

    let wrong_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "region_id",
        ArrowDataType::Int32,
        false,
    )]));
    let wrong_batch =
        RecordBatch::try_new(wrong_schema, vec![Arc::new(Int32Array::from(vec![0; 8]))]).unwrap();
    let err = engine.execute_prepared_transient(&plan, wrong_batch, gpu);
    assert!(err.is_err(), "mismatched batch schema must be rejected");
}

#[test]
#[ignore = "gpu: transient streaming"]
fn transient_groupby_on_colliding_utf8_table_ignores_permanent_dict() {
    use arrow_array::StringArray;
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("city", ArrowDataType::Utf8, false),
        ArrowField::new("amount", ArrowDataType::Int64, false),
    ]));

    // Permanent table has 3 rows with cities ["nyc", "sfo", "nyc"].
    let perm = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["nyc", "sfo", "nyc"])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    engine.register_table("sales", perm).expect("register perm");

    // Transient batch has colliding table name "sales", EQUAL row count (3),
    // and completely different Utf8 values ["chi", "bos", "chi"].
    let transient = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["chi", "bos", "chi"])),
            Arc::new(Int64Array::from(vec![100, 200, 300])),
        ],
    )
    .unwrap();

    let out = engine
        .sql_on_batch(
            "sales",
            transient,
            "SELECT city, SUM(amount) AS total FROM sales GROUP BY city ORDER BY city",
        )
        .expect("transient groupby on colliding utf8 table")
        .into_record_batch();

    assert_eq!(out.num_rows(), 2);
    let cities = out
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("Utf8 city column");
    let totals = out
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("Int64 total column");
    assert_eq!(cities.value(0), "bos");
    assert_eq!(totals.value(0), 200);
    assert_eq!(cities.value(1), "chi");
    assert_eq!(totals.value(1), 400);

    // Permanent table's dictionary and rows must still be intact afterwards.
    let perm_out = engine
        .sql("SELECT city, SUM(amount) AS total FROM sales GROUP BY city ORDER BY city")
        .expect("permanent groupby after transient")
        .into_record_batch();
    assert_eq!(perm_out.num_rows(), 2);
    let perm_cities = perm_out
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let perm_totals = perm_out
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(perm_cities.value(0), "nyc");
    assert_eq!(perm_totals.value(0), 40);
    assert_eq!(perm_cities.value(1), "sfo");
    assert_eq!(perm_totals.value(1), 20);
}

#[test]
#[ignore = "gpu: transient streaming"]
fn transient_self_subquery_falls_back_or_rejects_colliding_permanent() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
    ]));

    // Case A: no colliding permanent table -> self-subquery must fall back cleanly
    // and evaluate against the transient batch (prices [10, 20, 30], avg = 20 -> 1 row > 20).
    let transient = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0])),
        ],
    )
    .unwrap();
    let out = engine
        .sql_on_batch(
            "__input_0",
            transient.clone(),
            "SELECT COUNT(region_id) FROM __input_0 WHERE price > (SELECT AVG(price) FROM __input_0)",
        )
        .expect("self-subquery without collision must succeed via fallback")
        .into_record_batch();
    assert_eq!(
        out.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        1
    );

    // Case B: colliding permanent table "sales" with prices [1, 1, 1] (avg = 1).
    // Self-subquery on transient "sales" must error instead of silently reading
    // the permanent table's avg=1 and returning 3.
    let perm = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Float64Array::from(vec![1.0, 1.0, 1.0])),
        ],
    )
    .unwrap();
    engine.register_table("sales", perm).expect("register perm");

    let err = engine.sql_on_batch(
        "sales",
        transient,
        "SELECT COUNT(region_id) FROM sales WHERE price > (SELECT AVG(price) FROM sales)",
    );
    assert!(
        err.is_err(),
        "self-subquery on colliding permanent table must fail instead of reading stale permanent rows"
    );

    // Permanent table remains intact.
    let perm_sum = engine
        .sql("SELECT SUM(price) FROM sales")
        .expect("perm still intact")
        .into_record_batch();
    assert!(
        (perm_sum
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0)
            - 3.0)
            .abs()
            < 1e-9
    );
}

#[test]
#[ignore = "gpu: transient streaming"]
fn parallel_encoders_roundtrip_exact_values_over_262k_rows() {
    use craton_bolt::exec::gpu_table::GpuColumnData;
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _engine = Engine::new().expect("Engine::new");
    const N: usize = 262_144 + 137;

    let vals_u8: Vec<i32> = (0..N).map(|i| (i % 251) as i32).collect();
    let vals_u16: Vec<i32> = (0..N).map(|i| (i % 40_000) as i32).collect();
    let fp_u8: Vec<f64> = (0..N).map(|i| ((i % 200) as f64) * 0.01 + 10.0).collect();
    let fp_u16: Vec<f64> = (0..N).map(|i| ((i % 10_000) as f64) * 0.01 - 5.0).collect();
    let mut dict_u8: Vec<f64> = (0..N).map(|i| ((i % 100) as f64).sqrt()).collect();
    // Unseen value past sample_len (65_536) exercises the parallel-chunk fallback.
    dict_u8[200_000] = std::f64::consts::PI;
    let dict_u16: Vec<f64> = (0..N).map(|i| ((i % 300) as f64).sqrt()).collect();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("narrow_u8", ArrowDataType::Int32, false),
        ArrowField::new("narrow_u16", ArrowDataType::Int32, false),
        ArrowField::new("fp_u8", ArrowDataType::Float64, false),
        ArrowField::new("fp_u16", ArrowDataType::Float64, false),
        ArrowField::new("dict_u8", ArrowDataType::Float64, false),
        ArrowField::new("dict_u16", ArrowDataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vals_u8.clone())),
            Arc::new(Int32Array::from(vals_u16.clone())),
            Arc::new(Float64Array::from(fp_u8.clone())),
            Arc::new(Float64Array::from(fp_u16.clone())),
            Arc::new(Float64Array::from(dict_u8.clone())),
            Arc::new(Float64Array::from(dict_u16.clone())),
        ],
    )
    .unwrap();

    let gt = GpuTable::from_record_batch(&batch).expect("parallel-encoded upload");
    assert_eq!(gt.n_rows, N);

    // 1. I32Narrow u8
    match &gt.column("narrow_u8").unwrap().data {
        GpuColumnData::I32Narrow {
            values,
            width,
            min_val,
            max_val,
            ..
        } => {
            assert_eq!((*width, *min_val, *max_val), (1, 0, 250));
            let host = values.to_vec().unwrap();
            assert_eq!(host.len(), N);
            for (i, &b) in host.iter().enumerate() {
                assert_eq!(b as i32, vals_u8[i], "narrow_u8 mismatch at {i}");
            }
        }
        other => panic!(
            "expected I32Narrow u8, got {:?}",
            std::mem::discriminant(other)
        ),
    }

    // 2. I32Narrow u16
    match &gt.column("narrow_u16").unwrap().data {
        GpuColumnData::I32Narrow {
            values,
            width,
            min_val,
            max_val,
            ..
        } => {
            assert_eq!((*width, *min_val, *max_val), (2, 0, 39_999));
            let host = values.to_vec().unwrap();
            assert_eq!(host.len(), N * 2);
            for (i, ch) in host.chunks_exact(2).enumerate() {
                let v = u16::from_ne_bytes([ch[0], ch[1]]) as i32;
                assert_eq!(v, vals_u16[i], "narrow_u16 mismatch at {i}");
            }
        }
        other => panic!(
            "expected I32Narrow u16, got {:?}",
            std::mem::discriminant(other)
        ),
    }

    // 3. F64Fixed u8
    match &gt.column("fp_u8").unwrap().data {
        GpuColumnData::F64Fixed {
            values,
            width,
            scale,
            min_scaled,
            ..
        } => {
            assert_eq!((*width, *scale), (1, 100));
            let host = values.to_vec().unwrap();
            for (i, &b) in host.iter().enumerate() {
                let dec = (*min_scaled + b as i64) as f64 / *scale as f64;
                assert!((dec - fp_u8[i]).abs() < 1e-12, "fp_u8 mismatch at {i}");
            }
        }
        other => panic!(
            "expected F64Fixed u8, got {:?}",
            std::mem::discriminant(other)
        ),
    }

    // 4. F64Fixed u16
    match &gt.column("fp_u16").unwrap().data {
        GpuColumnData::F64Fixed {
            values,
            width,
            scale,
            min_scaled,
            ..
        } => {
            assert_eq!((*width, *scale), (2, 100));
            let host = values.to_vec().unwrap();
            for (i, ch) in host.chunks_exact(2).enumerate() {
                let u = u16::from_ne_bytes([ch[0], ch[1]]) as i64;
                let dec = (*min_scaled + u) as f64 / *scale as f64;
                assert!((dec - fp_u16[i]).abs() < 1e-12, "fp_u16 mismatch at {i}");
            }
        }
        other => panic!(
            "expected F64Fixed u16, got {:?}",
            std::mem::discriminant(other)
        ),
    }

    // 5. F64Dict u8 (with tail-unseen fallback)
    match &gt.column("dict_u8").unwrap().data {
        GpuColumnData::F64Dict {
            indices,
            index_width,
            dict,
            host_dict,
            ..
        } => {
            assert_eq!(*index_width, 1);
            assert_eq!(dict.to_vec().unwrap().as_slice(), host_dict.as_ref());
            let host = indices.to_vec().unwrap();
            for (i, &idx) in host.iter().enumerate() {
                assert_eq!(
                    host_dict[idx as usize].to_bits(),
                    dict_u8[i].to_bits(),
                    "dict_u8 mismatch at {i}"
                );
            }
        }
        other => panic!(
            "expected F64Dict u8, got {:?}",
            std::mem::discriminant(other)
        ),
    }

    // 6. F64Dict u16
    match &gt.column("dict_u16").unwrap().data {
        GpuColumnData::F64Dict {
            indices,
            index_width,
            dict,
            host_dict,
            ..
        } => {
            assert_eq!(*index_width, 2);
            assert_eq!(dict.to_vec().unwrap().as_slice(), host_dict.as_ref());
            let host = indices.to_vec().unwrap();
            for (i, ch) in host.chunks_exact(2).enumerate() {
                let idx = u16::from_ne_bytes([ch[0], ch[1]]) as usize;
                assert_eq!(
                    host_dict[idx].to_bits(),
                    dict_u16[i].to_bits(),
                    "dict_u16 mismatch at {i}"
                );
            }
        }
        other => panic!(
            "expected F64Dict u16, got {:?}",
            std::mem::discriminant(other)
        ),
    }
}

#[test]
#[ignore = "gpu: transient streaming"]
fn held_prepared_transient_plan_rejects_stale_permanent_table_and_missing_gpu_columns() {
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");
    let ref_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        ArrowDataType::Int32,
        false,
    )]));
    let ref_v1 = RecordBatch::try_new(
        ref_schema.clone(),
        vec![Arc::new(Int32Array::from(vec![0]))],
    )
    .unwrap();
    engine.register_table("active_regions", ref_v1).unwrap();

    let batch = make_wide_sales_batch(0, 12);
    let sql =
        "SELECT COUNT(region_id) FROM __input_0 WHERE region_id IN (SELECT id FROM active_regions)";
    let plan = engine
        .prepare_transient_sql("__input_0", batch.schema(), sql)
        .expect("prepare");

    // Missing required column in uploaded GpuTable must be rejected cleanly.
    let wrong_gt = GpuTable::from_record_batch_projected(&batch, &["unused_i64"]).unwrap();
    let missing_err = engine
        .execute_prepared_transient(&plan, batch.clone(), wrong_gt)
        .expect_err("missing required column must fail");
    assert!(
        missing_err.to_string().contains("missing required column"),
        "unexpected error: {missing_err}"
    );

    // Mutate permanent table -> held plan must be rejected as stale instead of
    // returning stale folded subquery results.
    let ref_v2 =
        RecordBatch::try_new(ref_schema, vec![Arc::new(Int32Array::from(vec![0, 1]))]).unwrap();
    engine.replace_table("active_regions", ref_v2).unwrap();

    let staged = plan.upload_batch_async(&batch).unwrap();
    let stale_err = engine
        .execute_prepared_transient_staged(&plan, batch.clone(), staged)
        .expect_err("stale held plan must fail");
    assert!(
        stale_err.to_string().contains("stale"),
        "unexpected error: {stale_err}"
    );

    // Pure single-table transient plan is NOT invalidated by unrelated permanent table changes.
    let pure_plan = engine
        .prepare_transient_sql(
            "__input_0",
            batch.schema(),
            "SELECT SUM(price) FROM __input_0",
        )
        .expect("prepare pure");
    let ref_v3 = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            ArrowDataType::Int32,
            false,
        )])),
        vec![Arc::new(Int32Array::from(vec![0, 1, 2]))],
    )
    .unwrap();
    engine.replace_table("active_regions", ref_v3).unwrap();
    let pure_staged = pure_plan.upload_batch_async(&batch).unwrap();
    let out = engine
        .execute_prepared_transient_staged(&pure_plan, batch, pure_staged)
        .expect("pure transient plan must still succeed")
        .into_record_batch();
    assert_eq!(out.num_rows(), 1);
}

#[test]
#[ignore = "gpu: transient streaming"]
fn staged_execution_error_cleans_up_stream_and_rejects_bad_dict_keys() {
    use arrow_array::{DictionaryArray, StringArray};
    let _g = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut engine = Engine::new().expect("Engine::new");

    // 1. Staged execution returning an early error (schema mismatch) while H2D
    //    is in flight must synchronize and clean up cleanly.
    let b1 = make_wide_sales_batch(0, 4096);
    let plan = engine
        .prepare_transient_sql("__input_0", b1.schema(), "SELECT SUM(price) FROM __input_0")
        .unwrap();
    let staged = plan.upload_batch_async(&b1).unwrap();
    let wrong_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "region_id",
        ArrowDataType::Int32,
        false,
    )]));
    let wrong_batch = RecordBatch::try_new(
        wrong_schema,
        vec![Arc::new(Int32Array::from(vec![0; 4096]))],
    )
    .unwrap();
    assert!(engine
        .execute_prepared_transient_staged(&plan, wrong_batch, staged)
        .is_err());

    // Subsequent staged execution still succeeds cleanly.
    let staged_ok = plan.upload_batch_async(&b1).unwrap();
    let ok_out = engine
        .execute_prepared_transient_staged(&plan, b1, staged_ok)
        .expect("execution after staged error")
        .into_record_batch();
    assert_eq!(ok_out.num_rows(), 1);

    // 2. Out-of-range Dictionary<Int32, Utf8> keys must be rejected at upload time.
    let bad_keys = Int32Array::from(vec![0, 5]);
    let dict_vals = StringArray::from(vec!["nyc", "sfo"]);
    let bad_dict = unsafe { DictionaryArray::new_unchecked(bad_keys, Arc::new(dict_vals)) };
    let bad_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "city",
        ArrowDataType::Dictionary(
            Box::new(ArrowDataType::Int32),
            Box::new(ArrowDataType::Utf8),
        ),
        false,
    )]));
    let bad_batch = RecordBatch::try_new(bad_schema, vec![Arc::new(bad_dict)]).unwrap();
    let err = GpuTable::from_record_batch(&bad_batch)
        .err()
        .expect("out-of-range dict key must be rejected");
    assert!(
        err.to_string().contains("out of range"),
        "unexpected error: {err}"
    );

    // 3. Valid Dictionary<Int32, Utf8> transient batch executes cleanly.
    let good_keys = Int32Array::from(vec![Some(0), Some(1), Some(0)]);
    let good_vals = StringArray::from(vec!["nyc", "sfo"]);
    let good_dict = DictionaryArray::try_new(good_keys, Arc::new(good_vals)).unwrap();
    let good_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new(
            "city",
            ArrowDataType::Dictionary(
                Box::new(ArrowDataType::Int32),
                Box::new(ArrowDataType::Utf8),
            ),
            true,
        ),
        ArrowField::new("amount", ArrowDataType::Int64, false),
    ]));
    let good_batch = RecordBatch::try_new(
        good_schema,
        vec![
            Arc::new(good_dict),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
        ],
    )
    .unwrap();
    let out = engine
        .sql_on_batch(
            "__input_0",
            good_batch,
            "SELECT city, SUM(amount) AS total FROM __input_0 GROUP BY city ORDER BY city",
        )
        .expect("valid dict utf8 transient batch")
        .into_record_batch();
    assert_eq!(out.num_rows(), 2);
}
