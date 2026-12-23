// SPDX-License-Identifier: Apache-2.0

//! End-to-end GPU execution integration tests for Filter+Project, HashAggregate,
//! Sort, and BroadcastHashJoin. Skips cleanly in `cuda-stub` mode or when no CUDA
//! GPU/driver is present on the host.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int32Type, Int64Type};
use arrow_array::{Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use craton_spark_jni::engine::{
    active_runtime, execute_plan, init_executor, register_broadcast_batch, shutdown_executor,
    unregister_broadcast_batch,
};
use parking_lot::Mutex;

static EXEC_LOCK: Mutex<()> = Mutex::new(());

fn ensure_gpu_runtime() -> bool {
    if cfg!(feature = "cuda-stub") {
        eprintln!("skipping engine_execution_test under cuda-stub");
        return false;
    }
    if let Err(err) = init_executor(0, 256 * 1024 * 1024, 0.65, None, false, true) {
        eprintln!("skipping engine_execution_test (CUDA init unavailable: {err})");
        return false;
    }
    matches!(active_runtime(), Ok(rt) if !rt.is_stub())
}

fn sample_batch() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 1, 3, 2])),
            Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0, 40.0, 50.0])),
        ],
    )
    .unwrap()
}

#[test]
fn executes_filter_project_hash_aggregate_sort_and_broadcast_join() {
    let _g = EXEC_LOCK.lock();
    shutdown_executor();
    if !ensure_gpu_runtime() {
        shutdown_executor();
        return;
    }

    let batch = sample_batch();

    // 1. Filter + Project (Track B JSON)
    let filter_project = r#"{
      "kind": "Project",
      "input": {
        "kind": "Filter",
        "input": {"kind": "Scan"},
        "predicate": "k >= 2"
      },
      "expressions": [
        {"expr": "k", "alias": "k"},
        {"expr": "v * 2.0", "alias": "v2"}
      ]
    }"#;
    let (fp_out, fp_stats) =
        execute_plan(batch.clone(), filter_project, None, &[]).expect("filter+project runs");
    assert_eq!(fp_out.num_rows(), 3);
    assert_eq!(fp_stats.rows_in, 5);
    assert_eq!(fp_stats.rows_out, 3);
    assert_eq!(fp_stats.tier_ordinal, 0);

    // 2. HashAggregate (Track A SQL)
    let (agg_out, agg_stats) = execute_plan(
        batch.clone(),
        "SELECT k, SUM(v) AS total FROM __input_0 GROUP BY k ORDER BY k ASC",
        None,
        &[],
    )
    .expect("hash aggregate runs");
    assert_eq!(agg_out.num_rows(), 3);
    assert_eq!(agg_stats.rows_out, 3);
    let keys = agg_out.column(0).as_primitive::<Int32Type>().values();
    let totals = agg_out.column(1).as_primitive::<Float64Type>().values();
    assert_eq!(keys, &[1, 2, 3]);
    assert_eq!(totals, &[40.0, 70.0, 40.0]);

    // 3. Sort (Track B JSON)
    let sort_plan = r#"{
      "kind": "Sort",
      "input": {"kind": "Scan", "columns": ["k", "v"]},
      "order_by": [{"expr": "v", "ascending": false}]
    }"#;
    let (sort_out, _) = execute_plan(batch.clone(), sort_plan, None, &[]).expect("sort runs");
    assert_eq!(
        sort_out.column(1).as_primitive::<Float64Type>().values(),
        &[50.0, 40.0, 30.0, 20.0, 10.0]
    );

    // 4. BroadcastHashJoin
    let b_schema = Arc::new(Schema::new(vec![
        Field::new("bk", DataType::Int32, false),
        Field::new("mult", DataType::Int64, false),
    ]));
    let b_batch = RecordBatch::try_new(
        b_schema,
        vec![
            Arc::new(Int32Array::from(vec![2, 3])),
            Arc::new(Int64Array::from(vec![100, 200])),
        ],
    )
    .unwrap();
    register_broadcast_batch(7, b_batch).expect("register broadcast succeeds");

    let join_plan = r#"{
      "kind": "BroadcastHashJoin",
      "left": {"kind": "Scan"},
      "right_table": "__broadcast_7",
      "join_type": "INNER",
      "condition": "k = bk",
      "output_columns": ["k", "mult"]
    }"#;
    let (join_out, _) =
        execute_plan(batch.clone(), join_plan, None, &[7]).expect("broadcast hash join runs");
    assert_eq!(join_out.num_rows(), 3);
    let mults = join_out.column(1).as_primitive::<Int64Type>().values();
    assert_eq!(mults.iter().sum::<i64>(), 400);

    // 5. BroadcastHashJoin with positional __build_0 + custom input_table_name
    let aliased_join_sql =
        "SELECT \"probe_custom\".\"k\" AS \"k\", \"__build_0\".\"mult\" AS \"mult\" \
         FROM \"probe_custom\" INNER JOIN \"__build_0\" ON \"probe_custom\".\"k\" = \"__build_0\".\"bk\"";
    let (aliased_out, _) = execute_plan(batch, aliased_join_sql, Some("probe_custom"), &[7])
        .expect("positional __build_0 + custom input_table_name join runs");
    assert_eq!(aliased_out.num_rows(), 3);
    let aliased_mults = aliased_out.column(1).as_primitive::<Int64Type>().values();
    assert_eq!(aliased_mults.iter().sum::<i64>(), 400);

    unregister_broadcast_batch(7).expect("unregister broadcast succeeds");
    shutdown_executor();
}
