// SPDX-License-Identifier: AGPL-3.0-only

//! Regression and end-to-end CUDA GPU tests for multi-column `GROUP BY` with
//! pre-aggregation (`agg pre+groupby`), wider key/aggregate dtypes, sentinel
//! collisions, NULL propagation, and integer `SUM` overflow.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float32Array, Float64Array,
    Int32Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{
    DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema, TimeUnit,
};
use craton_bolt::plan::{
    lower_physical, parse_sql, DataType, Field, MemTableProvider, PhysicalPlan, Schema,
};
use craton_bolt::BoltError;

// ---------------------------------------------------------------------------
// Host-always planner / lowering checks (run under both `cuda-stub` and CUDA).
// ---------------------------------------------------------------------------

#[test]
fn q2_region_category_rev_lowers_to_aggregate_with_pre_and_two_group_keys() {
    let mut provider = MemTableProvider::new();
    provider.register(
        "sales",
        Schema::new(vec![
            Field::new("region_id", DataType::Int32, false),
            Field::new("category_id", DataType::Int32, false),
            Field::new("order_day", DataType::Int32, false),
            Field::new("quantity", DataType::Int32, false),
            Field::new("price", DataType::Float64, false),
            Field::new("discount", DataType::Float64, false),
        ]),
    );

    let sql = "SELECT region_id, category_id, \
                      SUM(quantity * price * (1.0 - discount / 100.0)) AS gross_revenue, \
                      AVG(price) AS avg_price, \
                      COUNT(*) AS order_lines \
               FROM sales \
               WHERE order_day >= 365 AND order_day < 1460 \
               GROUP BY region_id, category_id";
    let logical = parse_sql(sql, &provider).expect("parse + plan");
    let phys = lower_physical(&logical).expect("lower");

    // Top node may be a rename Project over Aggregate; unwrap if present.
    let agg_node = match &phys {
        PhysicalPlan::Project { input, .. } => input.as_ref(),
        other => other,
    };
    match agg_node {
        PhysicalPlan::Aggregate { pre, aggregate, .. } => {
            assert!(pre.is_some(), "q2 must lower with pre = Some(_)");
            assert_eq!(aggregate.group_by.len(), 2, "must carry 2 GROUP BY keys");
            assert_eq!(aggregate.aggregates.len(), 3);
        }
        other => panic!("expected PhysicalPlan::Aggregate, got {other:?}"),
    }
}

#[test]
fn utf8_key_with_computed_sum_lowers_to_aggregate_over_input() {
    let mut provider = MemTableProvider::new();
    provider.register(
        "sales",
        Schema::new(vec![
            Field::new("region", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
            Field::new("qty", DataType::Int32, false),
        ]),
    );

    let logical = parse_sql(
        "SELECT region, SUM(price * qty) AS rev FROM sales GROUP BY region",
        &provider,
    )
    .expect("parse + plan");
    let phys = lower_physical(&logical).expect("lower");
    let inner = match &phys {
        PhysicalPlan::Project { input, .. } => input.as_ref(),
        other => other,
    };
    assert!(
        matches!(inner, PhysicalPlan::AggregateOverInput { .. }),
        "Utf8 key alongside computed SUM must materialise feeds rather than put Utf8 in pre.outputs: {inner:?}"
    );
}

// ---------------------------------------------------------------------------
// End-to-end CUDA GPU tests (`--ignored --test-threads=1`).
// ---------------------------------------------------------------------------

fn build_q2_sales_batch(n: usize) -> RecordBatch {
    let mut region_id = Vec::with_capacity(n);
    let mut category_id = Vec::with_capacity(n);
    let mut order_day = Vec::with_capacity(n);
    let mut quantity = Vec::with_capacity(n);
    let mut price = Vec::with_capacity(n);
    let mut discount = Vec::with_capacity(n);

    for i in 0..n {
        region_id.push((i % 5) as i32);
        category_id.push(((i / 3) % 7) as i32);
        order_day.push(((i * 37) % 1800) as i32);
        quantity.push(((i % 9) + 1) as i32);
        price.push(10.0 + ((i % 23) as f64) * 1.25);
        discount.push(((i * 5) % 30) as f64);
    }

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, false),
        ArrowField::new("category_id", ArrowDataType::Int32, false),
        ArrowField::new("order_day", ArrowDataType::Int32, false),
        ArrowField::new("quantity", ArrowDataType::Int32, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
        ArrowField::new("discount", ArrowDataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(region_id)) as ArrayRef,
            Arc::new(Int32Array::from(category_id)) as ArrayRef,
            Arc::new(Int32Array::from(order_day)) as ArrayRef,
            Arc::new(Int32Array::from(quantity)) as ArrayRef,
            Arc::new(Float64Array::from(price)) as ArrayRef,
            Arc::new(Float64Array::from(discount)) as ArrayRef,
        ],
    )
    .expect("q2 sales batch")
}

#[test]
#[ignore = "gpu:e2e"]
fn e2e_q2_region_category_rev_exact_benchmark_query() {
    use craton_bolt::Engine;

    let batch = build_q2_sales_batch(4_096);
    let r_col = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let c_col = batch
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let d_col = batch
        .column(2)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let q_col = batch
        .column(3)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let p_col = batch
        .column(4)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let disc_col = batch
        .column(5)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();

    let mut expected: HashMap<(i32, i32), (f64, f64, i64)> = HashMap::new();
    for i in 0..batch.num_rows() {
        let day = d_col.value(i);
        if (365..1460).contains(&day) {
            let key = (r_col.value(i), c_col.value(i));
            let rev = (q_col.value(i) as f64) * p_col.value(i) * (1.0 - disc_col.value(i) / 100.0);
            let entry = expected.entry(key).or_insert((0.0, 0.0, 0));
            entry.0 += rev;
            entry.1 += p_col.value(i);
            entry.2 += 1;
        }
    }
    let mut want_keys: Vec<(i32, i32)> = expected.keys().copied().collect();
    want_keys.sort_unstable();

    let mut engine = Engine::new().expect("ctx");
    engine.register_table("sales", batch).unwrap();

    let q2_sql = "SELECT region_id, category_id, \
                       SUM(quantity * price * (1.0 - discount / 100.0)) AS gross_revenue, \
                       AVG(price) AS avg_price, \
                       COUNT(*) AS order_lines \
                FROM sales \
                WHERE order_day >= 365 AND order_day < 1460 \
                GROUP BY region_id, category_id \
                ORDER BY region_id, category_id";
    let dp_before = craton_bolt::metrics()
        .counter(craton_bolt::Counter::DevicePipelines)
        .get();
    let h = engine.sql(q2_sql).expect("q2 sql");
    let dp_after_sql = craton_bolt::metrics()
        .counter(craton_bolt::Counter::DevicePipelines)
        .get();
    assert!(
        dp_after_sql > dp_before,
        "q2 sql must execute on resident-VRAM DevicePipelines"
    );
    let h_exec = engine.execute_sql(q2_sql).expect("q2 execute_sql");
    let dp_after_exec = craton_bolt::metrics()
        .counter(craton_bolt::Counter::DevicePipelines)
        .get();
    assert!(
        dp_after_exec > dp_after_sql,
        "q2 execute_sql must also route through resident-VRAM DevicePipelines"
    );
    let out = h.record_batch();
    assert_eq!(out.num_rows(), want_keys.len());
    assert_eq!(h_exec.record_batch().num_rows(), want_keys.len());

    let out_r = out.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let out_c = out.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
    let out_rev = out
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let out_avg = out
        .column(3)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let out_cnt = out.column(4).as_any().downcast_ref::<Int64Array>().unwrap();

    for (row, &key) in want_keys.iter().enumerate() {
        let (sum_rev, sum_price, cnt) = expected[&key];
        assert_eq!((out_r.value(row), out_c.value(row)), key);
        assert!(
            (out_rev.value(row) - sum_rev).abs() < 1e-6,
            "key {key:?}: rev got {}, want {}",
            out_rev.value(row),
            sum_rev
        );
        assert!(
            (out_avg.value(row) - (sum_price / cnt as f64)).abs() < 1e-9,
            "key {key:?}: avg got {}, want {}",
            out_avg.value(row),
            sum_price / cnt as f64
        );
        assert_eq!(out_cnt.value(row), cnt);
    }
}

#[test]
#[ignore = "gpu:e2e"]
fn e2e_multicol_count_star_without_where_and_pg_bolt_int32_float64_key() {
    use craton_bolt::Engine;

    // Covers both:
    // 1. Bare `SELECT a, b, COUNT(*) FROM t GROUP BY a, b` (still hits pre = Some(_))
    // 2. pg-bolt `q2_multi_col`: `(Int32, Float64)` key (96 bits > 64 + float key)
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, false),
        ArrowField::new("tax", ArrowDataType::Float64, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
        ArrowField::new("active", ArrowDataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2, 2])) as ArrayRef,
            Arc::new(Float64Array::from(vec![0.05, 0.05, 0.10, 0.05, 0.10, -0.0])) as ArrayRef,
            Arc::new(Float64Array::from(vec![
                100.0, 200.0, 50.0, 80.0, 120.0, 40.0,
            ])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 1, 0, 1, 1, 1])) as ArrayRef,
        ],
    )
    .unwrap();

    let mut engine = Engine::new().expect("ctx");
    engine.register_table("sales", batch).unwrap();

    let bare = engine
        .sql("SELECT region_id, active, COUNT(*) AS n FROM sales GROUP BY region_id, active ORDER BY region_id, active")
        .expect("bare multicol COUNT(*)");
    let b_out = bare.record_batch();
    assert_eq!(b_out.num_rows(), 3);
    let cnts = b_out
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(cnts.values(), &[1, 2, 3]);

    let wide_float = engine
        .sql(
            "SELECT region_id, tax, SUM(price * (1.0 - tax)) AS net, COUNT(*) AS n \
             FROM sales WHERE active = 1 GROUP BY region_id, tax ORDER BY region_id, tax",
        )
        .expect("pg-bolt (Int32, Float64) key with pre");
    let wf_out = wide_float.record_batch();
    // Surviving rows for active=1: (1, 0.05)x2, (2, 0.0), (2, 0.05), (2, 0.10) -> 4 groups.
    assert_eq!(wf_out.num_rows(), 4);
    let wf_r = wf_out
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let wf_tax = wf_out
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let wf_net = wf_out
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let wf_n = wf_out
        .column(3)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(wf_r.values(), &[1, 2, 2, 2]);
    assert!((wf_tax.value(0) - 0.05).abs() < 1e-12);
    assert!((wf_net.value(0) - 285.0).abs() < 1e-9);
    assert_eq!(wf_n.values(), &[2, 1, 1, 1]);
}

#[test]
#[ignore = "gpu:e2e"]
fn e2e_mixed_keys_three_cols_high_card_and_sentinel_collision() {
    use craton_bolt::Engine;

    let mut engine = Engine::new().expect("ctx");

    // 1. Mixed (Int32, Int64), (Int64, Utf8), and 3-col (Int32, Int32, Int32).
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", ArrowDataType::Int32, false),
        ArrowField::new("b64", ArrowDataType::Int64, false),
        ArrowField::new("c", ArrowDataType::Int32, false),
        ArrowField::new("label", ArrowDataType::Utf8, false),
        ArrowField::new("v", ArrowDataType::Float64, false),
        ArrowField::new("keep", ArrowDataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            // Include `(i32::MIN, 0)` on `a, c` to exercise packed `i64::MIN` sentinel collision!
            Arc::new(Int32Array::from(vec![i32::MIN, i32::MIN, 1, 1, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![100, 100, 200, 300, 200])) as ArrayRef,
            Arc::new(Int32Array::from(vec![0, 0, 5, 5, 6])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                "east", "east", "west", "west", "east",
            ])) as ArrayRef,
            Arc::new(Float64Array::from(vec![10.0, 15.0, 20.0, 99.0, 30.0])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 1, 1, 0, 1])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("mix", batch).unwrap();

    // Sentinel collision: `(i32::MIN, 0)` packs to `0x8000_0000_0000_0000 == i64::MIN`!
    let sent = engine
        .sql("SELECT a, c, SUM(v * 2.0) AS s, COUNT(*) AS n FROM mix WHERE keep = 1 GROUP BY a, c ORDER BY a, c")
        .expect("sentinel-colliding 2-col packed key with pre");
    let s_out = sent.record_batch();
    assert_eq!(s_out.num_rows(), 3);
    assert_eq!(
        s_out
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &[i32::MIN, 1, 2]
    );
    assert_eq!(
        s_out
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &[0, 5, 6]
    );
    let s_sums = s_out
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert!((s_sums.value(0) - 50.0).abs() < 1e-9);
    assert!((s_sums.value(1) - 40.0).abs() < 1e-9);
    assert!((s_sums.value(2) - 60.0).abs() < 1e-9);

    // Mixed (Int64, Utf8) with WHERE + computed SUM.
    let i64_utf8 = engine
        .sql("SELECT b64, label, SUM(v * 2.0) AS s, COUNT(*) AS n FROM mix WHERE keep = 1 GROUP BY b64, label ORDER BY b64, label")
        .expect("(Int64, Utf8) with pre");
    let u_out = i64_utf8.record_batch();
    assert_eq!(u_out.num_rows(), 3);
    let u_b64 = u_out
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let u_lbl = u_out
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let u_sum = u_out
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(u_b64.values(), &[100, 200, 200]);
    assert_eq!(u_lbl.value(0), "east");
    assert_eq!(u_lbl.value(1), "east");
    assert_eq!(u_lbl.value(2), "west");
    assert!((u_sum.value(0) - 50.0).abs() < 1e-9);
    assert!((u_sum.value(1) - 60.0).abs() < 1e-9);
    assert!((u_sum.value(2) - 40.0).abs() < 1e-9);

    // 3-column GROUP BY with WHERE + computed SUM.
    let three = engine
        .sql("SELECT a, b64, c, SUM(v + 1.0) AS s FROM mix WHERE keep = 1 GROUP BY a, b64, c ORDER BY a, b64, c")
        .expect("3-col GROUP BY with pre");
    assert_eq!(three.record_batch().num_rows(), 3);

    // Empty post-filter result: 0 rows survive -> 0 groups (empty RecordBatch).
    let empty = engine
        .sql("SELECT a, c, SUM(v * 2.0), COUNT(*) FROM mix WHERE keep = 99 GROUP BY a, c")
        .expect("empty post-filter GROUP BY");
    assert_eq!(empty.record_batch().num_rows(), 0);
    assert_eq!(empty.record_batch().num_columns(), 4);

    // High-cardinality 2-key Tier-2 with pre: 12,000 rows over 3,000 (k1, k2) groups.
    let n = 12_000usize;
    let k1: Vec<i32> = (0..n).map(|i| ((i * 7) % 60) as i32).collect();
    let k2: Vec<i32> = (0..n).map(|i| ((i * 13) % 50) as i32).collect();
    let val: Vec<f64> = (0..n).map(|i| (i % 17) as f64 + 0.5).collect();
    let flt: Vec<i32> = (0..n).map(|i| (i % 4) as i32).collect();
    let mut hc_expected: HashMap<(i32, i32), f64> = HashMap::new();
    for i in 0..n {
        if flt[i] > 0 {
            *hc_expected.entry((k1[i], k2[i])).or_insert(0.0) += val[i] * 3.0;
        }
    }
    let hc_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k1", ArrowDataType::Int32, false),
            ArrowField::new("k2", ArrowDataType::Int32, false),
            ArrowField::new("val", ArrowDataType::Float64, false),
            ArrowField::new("flt", ArrowDataType::Int32, false),
        ])),
        vec![
            Arc::new(Int32Array::from(k1)) as ArrayRef,
            Arc::new(Int32Array::from(k2)) as ArrayRef,
            Arc::new(Float64Array::from(val)) as ArrayRef,
            Arc::new(Int32Array::from(flt)) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("hc", hc_batch).unwrap();

    let hc_out = engine
        .sql("SELECT k1, k2, SUM(val * 3.0) FROM hc WHERE flt > 0 GROUP BY k1, k2")
        .expect("high-card 2-key Tier-2 with pre")
        .into_record_batch();
    assert_eq!(hc_out.num_rows(), hc_expected.len());
    let ok1 = hc_out
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let ok2 = hc_out
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let osum = hc_out
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..hc_out.num_rows() {
        let want = hc_expected[&(ok1.value(i), ok2.value(i))];
        assert!((osum.value(i) - want).abs() < 1e-6);
    }
}

#[test]
#[ignore = "gpu:e2e"]
fn e2e_temporal_bool_decimal_groupby_and_scalar_pre() {
    use craton_bolt::Engine;

    let mut engine = Engine::new().expect("ctx");

    let dec_arr = Decimal128Array::from(vec![Some(1050i128), Some(2025), Some(500), Some(3000)])
        .with_precision_and_scale(12, 2)
        .unwrap();
    let ts_arr = TimestampMicrosecondArray::from(vec![
        1_700_000_000_000_000i64,
        1_700_000_000_000_000,
        1_700_086_400_000_000,
        1_700_086_400_000_000,
    ])
    .with_timezone("UTC");

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region", ArrowDataType::Int32, false),
        ArrowField::new("d", ArrowDataType::Date32, false),
        ArrowField::new(
            "ts",
            ArrowDataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        ArrowField::new("flag", ArrowDataType::Boolean, false),
        ArrowField::new("amt", ArrowDataType::Decimal128(12, 2), true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 2])) as ArrayRef,
            Arc::new(Date32Array::from(vec![19_723, 19_723, 19_724, 19_724])) as ArrayRef,
            Arc::new(ts_arr) as ArrayRef,
            Arc::new(BooleanArray::from(vec![true, true, false, true])) as ArrayRef,
            Arc::new(dec_arr) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("events", batch).unwrap();

    // (Int32, Date32) packed 2-col key + Decimal128 SUM + Bool WHERE filter!
    let by_date = engine
        .sql("SELECT region, d, SUM(amt * 2), COUNT(*) FROM events WHERE flag = TRUE GROUP BY region, d ORDER BY region, d")
        .expect("(Int32, Date32) + Decimal128 pre");
    let bd = by_date.record_batch();
    assert_eq!(bd.num_rows(), 2);
    let bd_d = bd.column(1).as_any().downcast_ref::<Date32Array>().unwrap();
    let bd_s = bd
        .column(2)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap();
    assert_eq!(bd_d.values(), &[19_723, 19_724]);
    // (1, 19723): (10.50 + 20.25) * 2 = 61.50 -> 6150; (2, 19724): 30.00 * 2 = 60.00 -> 6000.
    assert_eq!(bd_s.value(0), 6150);
    assert_eq!(bd_s.value(1), 6000);

    // Decimal128 GROUP BY key + Timestamp MIN/MAX (preserves UTC tz) with WHERE!
    let by_ts = engine
        .sql("SELECT ts, SUM(amt) FROM events WHERE region >= 1 GROUP BY ts ORDER BY ts")
        .expect("Timestamp key with pre");
    let bt = by_ts.record_batch();
    assert_eq!(bt.num_rows(), 2);
    assert_eq!(
        bt.schema().field(0).data_type(),
        &ArrowDataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
    );

    // Scalar pre-agg (`agg_with_pre`) over Bool filter + Decimal128 expression + Date32 MIN/MAX!
    let scalar = engine
        .sql("SELECT SUM(amt * 2), MIN(d), MAX(d), COUNT(*) FROM events WHERE flag = TRUE")
        .expect("scalar agg_with_pre over Decimal128 + Date32 + Bool");
    let sc = scalar.record_batch();
    assert_eq!(sc.num_rows(), 1);
    assert_eq!(
        sc.column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        12150
    );
    assert_eq!(
        sc.column(1)
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap()
            .value(0),
        19_723
    );
    assert_eq!(
        sc.column(2)
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap()
            .value(0),
        19_724
    );
    assert_eq!(
        sc.column(3)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        3
    );
}

#[test]
#[ignore = "gpu:e2e"]
fn e2e_null_keys_all_null_group_rollup_and_sum_overflow_with_pre() {
    use craton_bolt::Engine;

    let mut engine = Engine::new().expect("ctx");

    // 1. Multi-column SQL-standard NULL keys + all-NULL value group with pre (`null_empty_groups`).
    // Group (1, 10): v = [10.0, NULL] -> sum=20.0, avg=10.0, count(v)=1, count(*)=2
    // Group (1, 20): v = [NULL, NULL] -> sum=NULL, avg=NULL, count(v)=0, count(*)=2
    // Group (1, NULL): v = [25.0, 75.0] -> sum=200.0, avg=50.0, count(v)=2, count(*)=2
    // Group (NULL, 10): v = [5.0] -> sum=10.0, avg=5.0, count(v)=1, count(*)=1
    // Group (NULL, NULL): v = [NULL] -> sum=NULL, avg=NULL, count(v)=0, count(*)=1
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k1", ArrowDataType::Int32, true),
        ArrowField::new("k2", ArrowDataType::Int32, true),
        ArrowField::new("v", ArrowDataType::Float64, true),
        ArrowField::new("keep", ArrowDataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                None,
                None,
            ])) as ArrayRef,
            Arc::new(Int32Array::from(vec![
                Some(10),
                Some(10),
                Some(20),
                Some(20),
                None,
                None,
                Some(10),
                None,
            ])) as ArrayRef,
            Arc::new(Float64Array::from(vec![
                Some(10.0),
                None,
                None,
                None,
                Some(25.0),
                Some(75.0),
                Some(5.0),
                None,
            ])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1; 8])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("nulls", batch).unwrap();

    let out = engine
        .sql(
            "SELECT k1, k2, SUM(v * 2.0) AS s, AVG(v) AS a, COUNT(v) AS cv, COUNT(*) AS cstar \
             FROM nulls WHERE keep = 1 GROUP BY k1, k2 ORDER BY k1 NULLS LAST, k2 NULLS LAST",
        )
        .expect("nulls multicol with pre")
        .into_record_batch();
    assert_eq!(out.num_rows(), 5);
    let k1_col = out.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let k2_col = out.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
    let s_col = out
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let a_col = out
        .column(3)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let cv_col = out.column(4).as_any().downcast_ref::<Int64Array>().unwrap();
    let cs_col = out.column(5).as_any().downcast_ref::<Int64Array>().unwrap();
    let keys: Vec<(Option<i32>, Option<i32>)> = (0..5)
        .map(|r| {
            (
                (!k1_col.is_null(r)).then(|| k1_col.value(r)),
                (!k2_col.is_null(r)).then(|| k2_col.value(r)),
            )
        })
        .collect();
    assert_eq!(
        keys,
        vec![
            (Some(1), Some(10)),
            (Some(1), Some(20)),
            (Some(1), None),
            (None, Some(10)),
            (None, None),
        ]
    );
    assert!(!s_col.is_null(0) && (s_col.value(0) - 20.0).abs() < 1e-9);
    assert!(
        s_col.is_null(1),
        "all-NULL group must surface SQL NULL for SUM"
    );
    assert!(!s_col.is_null(2) && (s_col.value(2) - 200.0).abs() < 1e-9);
    assert!(!s_col.is_null(3) && (s_col.value(3) - 10.0).abs() < 1e-9);
    assert!(s_col.is_null(4));
    assert!(!a_col.is_null(0) && (a_col.value(0) - 10.0).abs() < 1e-9);
    assert!(
        a_col.is_null(1),
        "all-NULL group must surface SQL NULL for AVG"
    );
    assert!(!a_col.is_null(2) && (a_col.value(2) - 50.0).abs() < 1e-9);
    assert!(!a_col.is_null(3) && (a_col.value(3) - 5.0).abs() < 1e-9);
    assert!(a_col.is_null(4));
    assert_eq!(cv_col.values(), &[1, 0, 2, 1, 0]);
    assert_eq!(cs_col.values(), &[2, 2, 2, 1, 1]);

    // Sentinel collisions (`i64::MIN` and `i64::MAX`) combined with NULL group keys.
    let sent_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowDataType::Int64, true),
            ArrowField::new("v", ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(i64::MIN),
                Some(i64::MAX),
                None,
                None,
                Some(i64::MIN),
            ])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10, 20, 3, 4, 5])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("sent_null", sent_batch).unwrap();
    let sent_out = engine
        .sql("SELECT k, SUM(v) AS s, COUNT(*) AS n FROM sent_null GROUP BY k ORDER BY k NULLS LAST")
        .expect("sentinel + NULL key groupby")
        .into_record_batch();
    assert_eq!(sent_out.num_rows(), 3);
    let sk = sent_out
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let ss = sent_out
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let sn = sent_out
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(sk.value(0), i64::MIN);
    assert_eq!(sk.value(1), i64::MAX);
    assert!(sk.is_null(2));
    assert_eq!(ss.values(), &[15, 20, 7]);
    assert_eq!(sn.values(), &[2, 1, 2]);

    // 2. ROLLUP over multi-column GROUP BY with WHERE + computed SUM.
    //    Surviving rows with `k2 IS NOT NULL` have keys (1, 10), (1, 20), and (NULL, 10):
    //      level (k1, k2): (1, 10), (1, 20), (NULL, 10)  -> 3 rows
    //      level (k1):     (1, NULL), (NULL, NULL)       -> 2 rows
    //      level ():       (NULL, NULL)                  -> 1 row
    //    Total SQL-standard ROLLUP rows = 6.
    let rollup = engine
        .sql("SELECT k1, k2, SUM(v * 2.0) FROM nulls WHERE keep = 1 AND k2 IS NOT NULL GROUP BY ROLLUP(k1, k2)")
        .expect("ROLLUP with pre")
        .into_record_batch();
    assert_eq!(rollup.num_rows(), 6);

    // 3. SUM(Int64) overflow with pre must raise BoltError::Type across BOTH
    //    packed 2-key (`groupby.rs`) AND wide 2-key (`groupby_wide.rs`).
    let ov_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("g1", ArrowDataType::Int32, false),
            ArrowField::new("g2", ArrowDataType::Int32, false),
            ArrowField::new("w1", ArrowDataType::Int64, false),
            ArrowField::new("w2", ArrowDataType::Int64, false),
            ArrowField::new("big", ArrowDataType::Int64, false),
            ArrowField::new("keep", ArrowDataType::Int32, false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![1, 1])) as ArrayRef,
            Arc::new(Int32Array::from(vec![2, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10, 10])) as ArrayRef,
            Arc::new(Int64Array::from(vec![20, 20])) as ArrayRef,
            Arc::new(Int64Array::from(vec![i64::MAX, 10])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 1])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("ov", ov_batch).unwrap();

    for sql in [
        "SELECT g1, g2, SUM(big) FROM ov WHERE keep = 1 GROUP BY g1, g2",
        "SELECT w1, w2, SUM(big) FROM ov WHERE keep = 1 GROUP BY w1, w2",
    ] {
        match engine.sql(sql) {
            Err(BoltError::Type(msg)) => {
                assert!(
                    msg.contains("SUM(integer) overflow"),
                    "unexpected overflow message for `{sql}`: {msg}"
                );
            }
            Ok(h) => panic!(
                "expected SUM(integer) overflow for `{sql}`, got {:?}",
                h.record_batch()
            ),
            Err(other) => panic!("expected BoltError::Type for `{sql}`, got {other:?}"),
        }
    }
}

#[test]
#[ignore = "requires CUDA runtime"]
fn e2e_resident_groupby_with_pre_matches_host_and_increments_device_pipelines() {
    use craton_bolt::metrics::{metrics, Counter};

    let mut engine = craton_bolt::Engine::new().expect("Engine::new failed");

    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("region_id", ArrowDataType::Int32, false),
            ArrowField::new("category_id", ArrowDataType::Int32, false),
            ArrowField::new("order_day", ArrowDataType::Int32, false),
            ArrowField::new("qty", ArrowDataType::Int32, false),
            ArrowField::new("price", ArrowDataType::Float64, false),
            ArrowField::new("weight_f32", ArrowDataType::Float32, false),
            ArrowField::new("flag", ArrowDataType::Boolean, false),
            ArrowField::new("f_key", ArrowDataType::Float64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2, 2])) as ArrayRef,
            Arc::new(Int32Array::from(vec![10, 10, 20, 10, 10, 20])) as ArrayRef,
            Arc::new(Int32Array::from(vec![200, 150, 250, 300, 310, 100])) as ArrayRef,
            Arc::new(Int32Array::from(vec![2, 99, 3, 4, 5, 99])) as ArrayRef,
            Arc::new(Float64Array::from(vec![10.0, 99.0, 20.0, 5.0, 15.0, 88.0])) as ArrayRef,
            Arc::new(Float32Array::from(vec![1.5, 9.0, 2.5, 3.0, 4.0, 8.0])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![
                true, true, false, true, false, true,
            ])) as ArrayRef,
            Arc::new(Float64Array::from(vec![
                0.0,
                -0.0,
                -0.0,
                f64::from_bits(0x7ff8_0000_0000_0001),
                f64::from_bits(0x7ff8_0000_0000_0099),
                1.0,
            ])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("res_sales", batch).unwrap();

    // 1) 2-col GROUP BY + WHERE + fused arithmetic pre + COUNT(*), SUM(Int32->Int64),
    //    SUM(Float32), AVG, MIN, MAX — must stay 100% VRAM-resident and increment DevicePipelines.
    let before = metrics().counter(Counter::DevicePipelines).get();
    let b = engine
        .sql(
            "SELECT region_id, category_id, \
                    SUM(qty * price) AS rev, \
                    SUM(qty) AS total_qty, \
                    SUM(weight_f32) AS total_w, \
                    AVG(price) AS avg_price, \
                    MIN(qty) AS min_q, \
                    MAX(qty) AS max_q, \
                    COUNT(*) AS cnt \
             FROM res_sales \
             WHERE order_day >= 180 \
             GROUP BY region_id, category_id \
             ORDER BY region_id, category_id",
        )
        .unwrap()
        .into_record_batch();
    let after = metrics().counter(Counter::DevicePipelines).get();
    assert!(
        after > before,
        "expected VRAM-resident groupby_with_pre to increment Counter::DevicePipelines ({before} -> {after})"
    );
    // Surviving rows (order_day >= 180):
    //   row 0: (1, 10), qty=2, price=10, w=1.5 -> rev=20, qty=2, w=1.5, avg=10, min=2, max=2, cnt=1
    //   row 2: (1, 20), qty=3, price=20, w=2.5 -> rev=60, qty=3, w=2.5, avg=20, min=3, max=3, cnt=1
    //   rows 3,4: (2, 10), qty=4,5, price=5,15, w=3,4 -> rev=20+75=95, qty=9, w=7.0, avg=10, min=4, max=5, cnt=2
    assert_eq!(b.num_rows(), 3);
    let r = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let c = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
    let rev = b.column(2).as_any().downcast_ref::<Float64Array>().unwrap();
    let tq = b.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
    let tw = b.column(4).as_any().downcast_ref::<Float32Array>().unwrap();
    let ap = b.column(5).as_any().downcast_ref::<Float64Array>().unwrap();
    let min_q = b.column(6).as_any().downcast_ref::<Int32Array>().unwrap();
    let max_q = b.column(7).as_any().downcast_ref::<Int32Array>().unwrap();
    let cnt = b.column(8).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(r.values().as_ref(), &[1, 1, 2]);
    assert_eq!(c.values().as_ref(), &[10, 20, 10]);
    assert_eq!(rev.values().as_ref(), &[20.0, 60.0, 95.0]);
    assert_eq!(tq.values().as_ref(), &[2, 3, 9]);
    assert_eq!(tw.values().as_ref(), &[1.5, 2.5, 7.0]);
    assert_eq!(ap.values().as_ref(), &[10.0, 20.0, 10.0]);
    assert_eq!(min_q.values().as_ref(), &[2, 3, 4]);
    assert_eq!(max_q.values().as_ref(), &[2, 3, 5]);
    assert_eq!(cnt.values().as_ref(), &[1, 1, 2]);

    // 2) 1-col Float64 key with -0.0 / +0.0 and distinct NaN payloads + AVG(Bool) on VRAM:
    let before2 = metrics().counter(Counter::DevicePipelines).get();
    let b2 = engine
        .sql(
            "SELECT f_key, COUNT(*) AS cnt, AVG(flag) AS flag_rate \
             FROM res_sales \
             WHERE order_day >= 180 \
             GROUP BY f_key",
        )
        .unwrap()
        .into_record_batch();
    let after2 = metrics().counter(Counter::DevicePipelines).get();
    assert!(
        after2 > before2,
        "expected 1-col Float64 resident groupby_with_pre to increment DevicePipelines"
    );
    // Surviving rows: row 0 (+0.0, true), row 2 (-0.0, false) -> merged +0.0 group (cnt=2, avg=0.5);
    //                 rows 3,4 (two NaN payloads, true & false) -> merged NaN group (cnt=2, avg=0.5).
    assert_eq!(b2.num_rows(), 2);
    let fk = b2
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let cnt2 = b2.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
    let fr = b2
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(fk.value(0).to_bits(), 0.0_f64.to_bits());
    assert!(fk.value(1).is_nan());
    assert_eq!(cnt2.values().as_ref(), &[2, 2]);
    assert_eq!(fr.values().as_ref(), &[0.5, 0.5]);

    // 3) Empty post-WHERE survival on resident fast path returns 0 rows cleanly:
    let before3 = metrics().counter(Counter::DevicePipelines).get();
    let b3 = engine
        .sql(
            "SELECT region_id, category_id, COUNT(*) AS cnt \
             FROM res_sales \
             WHERE order_day > 9999 \
             GROUP BY region_id, category_id",
        )
        .unwrap()
        .into_record_batch();
    let after3 = metrics().counter(Counter::DevicePipelines).get();
    assert!(after3 > before3);
    assert_eq!(b3.num_rows(), 0);
}

#[test]
#[ignore = "requires CUDA runtime"]
fn e2e_direct_shmem_replace_bounds_sparse_high_card_and_worker_drop() {
    use craton_bolt::metrics::{metrics, Counter};

    let mut engine = craton_bolt::Engine::new().expect("Engine::new failed");

    // 1) Bounds-cache invalidation across `replace_table` with identical row count
    //    (so `mem_pool` reuses the exact same `CUdeviceptr`s) + `.shared` direct path (`R <= 1024`).
    let n = 512usize;
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k1", ArrowDataType::Int32, false),
        ArrowField::new("k2", ArrowDataType::Int32, false),
        ArrowField::new("v_i64", ArrowDataType::Int64, false),
    ]));
    let b_narrow = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(
                (0..n).map(|i| (i % 4) as i32).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..n).map(|i| ((i / 4) % 8) as i32).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i as i64) * 10 - 500).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("dyn_bounds", b_narrow).unwrap();

    let before = metrics().counter(Counter::DevicePipelines).get();
    let r1 = engine
        .sql("SELECT k1, k2, SUM(v_i64), MIN(v_i64), MAX(v_i64), COUNT(*) FROM dyn_bounds GROUP BY k1, k2")
        .unwrap()
        .into_record_batch();
    assert!(metrics().counter(Counter::DevicePipelines).get() > before);
    assert_eq!(r1.num_rows(), 32);

    // Replace with negative & shifted domain `k1 in -100..-90`, `k2 in 500..550` (`R = 10 * 51 = 510 <= 1024`),
    // same row count `n = 512`. If stale `[0..3] x [0..7]` bounds survived pool recycling, this would corrupt slots.
    let mut expected_neg: HashMap<(i32, i32), (i64, i64, i64, i64)> = HashMap::new();
    let mut k1_neg = Vec::with_capacity(n);
    let mut k2_neg = Vec::with_capacity(n);
    let mut v_neg = Vec::with_capacity(n);
    for i in 0..n {
        let a = -100 + (i % 10) as i32;
        let b = 500 + ((i * 7) % 50) as i32;
        let v = (i as i64) * 3 - 1000;
        k1_neg.push(a);
        k2_neg.push(b);
        v_neg.push(v);
        let e = expected_neg
            .entry((a, b))
            .or_insert((0, i64::MAX, i64::MIN, 0));
        e.0 += v;
        e.1 = e.1.min(v);
        e.2 = e.2.max(v);
        e.3 += 1;
    }
    let b_shifted = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(k1_neg)) as ArrayRef,
            Arc::new(Int32Array::from(k2_neg)) as ArrayRef,
            Arc::new(Int64Array::from(v_neg)) as ArrayRef,
        ],
    )
    .unwrap();
    engine.replace_table("dyn_bounds", b_shifted).unwrap();

    let before2 = metrics().counter(Counter::DevicePipelines).get();
    let r2 = engine
        .sql("SELECT k1, k2, SUM(v_i64), MIN(v_i64), MAX(v_i64), COUNT(*) FROM dyn_bounds GROUP BY k1, k2")
        .unwrap()
        .into_record_batch();
    assert!(metrics().counter(Counter::DevicePipelines).get() > before2);
    assert_eq!(r2.num_rows(), expected_neg.len());
    let c_k1 = r2.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let c_k2 = r2.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
    let c_sum = r2.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
    let c_min = r2.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
    let c_max = r2.column(4).as_any().downcast_ref::<Int64Array>().unwrap();
    let c_cnt = r2.column(5).as_any().downcast_ref::<Int64Array>().unwrap();
    let mut prev_pair: Option<(i32, i32)> = None;
    for row in 0..r2.num_rows() {
        let pair = (c_k1.value(row), c_k2.value(row));
        if let Some(p) = prev_pair {
            assert!(
                p < pair,
                "direct unpack must emit strictly ascending (k1, k2): {p:?} vs {pair:?}"
            );
        }
        prev_pair = Some(pair);
        let want = expected_neg[&pair];
        assert_eq!(
            (
                c_sum.value(row),
                c_min.value(row),
                c_max.value(row),
                c_cnt.value(row)
            ),
            want
        );
    }

    // Cross-thread drop of zero-copy pinned Arrow RecordBatch on a fresh OS thread with no CUDA context.
    std::thread::spawn(move || {
        assert_eq!(r2.num_rows(), expected_neg.len());
        drop(r2);
    })
    .join()
    .expect("worker thread drop");

    // 2) Sparse high-cardinality (> 65_536 groups, span > DIRECT_MAX_SLOTS = 4_194_304)
    //    exercising `compile_fused_groupby_kernel` + `compile_hash_unpack_kernel` (`emit_packed = false`).
    let n_sparse = 90_000usize;
    let sparse_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id_hi", ArrowDataType::Int32, false),
            ArrowField::new("id_lo", ArrowDataType::Int32, false),
            ArrowField::new("val", ArrowDataType::Float64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(
                (0..n_sparse)
                    .map(|i| ((i % 75_000) * 100) as i32)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..n_sparse)
                    .map(|i| -50_000 + (i % 75_000) as i32)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Float64Array::from(vec![1.5f64; n_sparse])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("sparse_hc", sparse_batch).unwrap();
    let before3 = metrics().counter(Counter::DevicePipelines).get();
    let r3 = engine
        .sql("SELECT id_hi, id_lo, SUM(val), COUNT(*) FROM sparse_hc GROUP BY id_hi, id_lo")
        .unwrap()
        .into_record_batch();
    assert!(metrics().counter(Counter::DevicePipelines).get() > before3);
    assert_eq!(r3.num_rows(), 75_000);
    let r3_cnt = r3.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
    let total_cnt: i64 = r3_cnt.values().iter().sum();
    assert_eq!(total_cnt, n_sparse as i64);

    // 3) Resident `SUM(Int64)` overflow must decline fused fast path and raise `BoltError::Type`.
    let ov_res = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 1])) as ArrayRef,
            Arc::new(Int32Array::from(vec![2, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![i64::MAX, 5])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("ov_res", ov_res).unwrap();
    match engine.sql("SELECT k1, k2, SUM(v_i64) FROM ov_res GROUP BY k1, k2") {
        Err(BoltError::Type(msg)) => assert!(msg.contains("SUM(integer) overflow"), "got: {msg}"),
        other => panic!("expected BoltError::Type overflow, got {other:?}"),
    }

    // 4) Compacted (`WHERE`) and uncompacted multi-column projections over `sparse_hc`
    //    exercise zero-copy `download_columns` + `alloc_gathered(uninit)` and `download_all_pinned`.
    let proj_all = engine
        .sql("SELECT id_hi, id_lo, val * 2.0 AS v2 FROM sparse_hc")
        .unwrap()
        .into_record_batch();
    assert_eq!(proj_all.num_rows(), n_sparse);
    let proj_v2 = proj_all
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(proj_v2.value(0), 3.0);

    let proj_filt = engine
        .sql("SELECT id_hi, id_lo, val * 2.0 AS v2 FROM sparse_hc WHERE id_lo >= 0")
        .unwrap()
        .into_record_batch();
    let want_filt = (0..n_sparse)
        .filter(|&i| -50_000 + (i % 75_000) as i32 >= 0)
        .count();
    assert_eq!(proj_filt.num_rows(), want_filt);

    // 5) Direct host-batch `execute_groupby_with_pre` runs fused path without bumping `DevicePipelines`.
    let mut prov = MemTableProvider::new();
    prov.register(
        "hb",
        Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("x", DataType::Float64, false),
        ]),
    );
    let hb_plan = lower_physical(
        &parse_sql(
            "SELECT a, b, SUM(x * 2.0) FROM hb WHERE a >= 0 GROUP BY a, b",
            &prov,
        )
        .unwrap(),
    )
    .unwrap();
    let agg_plan = match hb_plan {
        PhysicalPlan::Project { input, .. } => *input,
        other => other,
    };
    let hb_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", ArrowDataType::Int32, false),
            ArrowField::new("b", ArrowDataType::Int32, false),
            ArrowField::new("x", ArrowDataType::Float64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(
                (0..512).map(|i| (i % 8) - 2).collect::<Vec<i32>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..512).map(|i| i % 5).collect::<Vec<i32>>(),
            )) as ArrayRef,
            Arc::new(Float64Array::from(vec![1.25f64; 512])) as ArrayRef,
        ],
    )
    .unwrap();
    let dp_before = metrics().counter(Counter::DevicePipelines).get();
    let hb_out =
        craton_bolt::exec::groupby_with_pre::execute_groupby_with_pre(&agg_plan, &hb_batch)
            .expect("host-batch fused groupby_with_pre");
    assert_eq!(
        metrics().counter(Counter::DevicePipelines).get(),
        dp_before,
        "host-batch fused path must not increment DevicePipelines"
    );
    assert_eq!(hb_out.num_rows(), 6 * 5);

    // 6) GPU `RES_BLOCK_SCAN` + single-sync (`r_slots <= 16_384`) and prefix-DMA (`r_slots > 16_384`)
    //    across partial group survival and empty (`total_groups == 0`) post-WHERE result.
    let med_n = 40_000usize;
    let med_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", ArrowDataType::Int32, false),
            ArrowField::new("b", ArrowDataType::Int32, false),
            ArrowField::new("v64", ArrowDataType::Int64, false),
            ArrowField::new("vf", ArrowDataType::Float64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(
                (0..med_n).map(|i| (i % 50) as i32).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..med_n)
                    .map(|i| ((i * 37) % 10_000) as i32)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                (0..med_n).map(|i| (i % 17 + 1) as i64).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Float64Array::from(vec![2.5f64; med_n])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("med_direct", med_batch).unwrap();
    // `r_slots = 50 * 10001 = 500_050 > 16_384` (`n_blocks = 62`), filtered to `a < 10`.
    let med_sub = engine
        .sql("SELECT a, b, SUM(v64), SUM(vf), COUNT(*) FROM med_direct WHERE a < 10 GROUP BY a, b")
        .unwrap()
        .into_record_batch();
    let med_cnt: i64 = med_sub
        .column(4)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .iter()
        .sum();
    assert_eq!(
        med_cnt,
        (0..med_n).filter(|&i| (i % 50) < 10).count() as i64
    );

    let med_empty = engine
        .sql("SELECT a, b, SUM(v64) FROM med_direct WHERE a > 999 GROUP BY a, b")
        .unwrap()
        .into_record_batch();
    assert_eq!(med_empty.num_rows(), 0);

    // 7) `execute_sql` plan-cache fast path + `get_or_build_debug_keyed` warm hit + DDL/DML invalidation.
    let q_exec = "SELECT a, SUM(vf * 2.0) FROM med_direct WHERE a < 5 GROUP BY a;";
    let r_exec1 = engine.execute_sql(q_exec).unwrap().into_record_batch();
    let hits_before = metrics().counter(Counter::PtxCacheHits).get();
    let r_exec2 = engine.execute_sql(q_exec).unwrap().into_record_batch();
    assert!(
        metrics().counter(Counter::PtxCacheHits).get() > hits_before,
        "warm execute_sql query must hit debug-keyed PTX module cache"
    );
    assert_eq!(r_exec1.num_rows(), 5);
    assert_eq!(r_exec2.num_rows(), 5);

    engine
        .execute_sql("INSERT INTO med_direct VALUES (3, 1, 100, 10.0);")
        .unwrap();
    let r_exec3 = engine.execute_sql(q_exec).unwrap().into_record_batch();
    let sum_after: f64 = r_exec3
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .iter()
        .sum();
    let sum_before: f64 = r_exec1
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .iter()
        .sum();
    assert!(
        (sum_after - (sum_before + 20.0)).abs() < 1e-6,
        "INSERT must invalidate execute_sql plan cache: {sum_before} -> {sum_after}"
    );
}

#[test]
#[ignore = "requires CUDA runtime"]
fn e2e_resident_utf8_dict_groupby_interval_bounds_and_presorted_order_by() {
    use craton_bolt::metrics::{metrics, Counter};

    let mut engine = craton_bolt::Engine::new().expect("Engine::new failed");

    // 1) Resident 2-key dictionary `Utf8` GROUP BY (bare + `WHERE` + computed `SUM(price * qty)`
    //    via `AggregateOverInput` fusion) + presorted `ORDER BY`.
    let n = 2048usize;
    let regions = ["APAC", "EMEA", "LATAM", "NA"];
    let cats = ["books", "games", "music", "tools"];
    let str_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("region", ArrowDataType::Utf8, false),
            ArrowField::new("cat", ArrowDataType::Utf8, false),
            ArrowField::new("qty", ArrowDataType::Int32, false),
            ArrowField::new("price", ArrowDataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| regions[(i * 3) % regions.len()]),
            )) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| cats[((i / 4) + 1) % cats.len()]),
            )) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..n).map(|i| (i % 7 + 1) as i32).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Float64Array::from(
                (0..n).map(|i| 10.0 + (i % 5) as f64).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("str_sales", str_batch).unwrap();

    let dp0 = metrics().counter(Counter::DevicePipelines).get();
    let r_bare = engine
        .sql("SELECT region, cat, SUM(price), COUNT(*) FROM str_sales GROUP BY region, cat ORDER BY region, cat")
        .unwrap()
        .into_record_batch();
    assert!(
        metrics().counter(Counter::DevicePipelines).get() > dp0,
        "resident 2-key Utf8 GROUP BY must run on GPU device pipeline"
    );
    assert_eq!(r_bare.num_rows(), 16);
    let r_col0 = r_bare
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(r_col0.value(0), "APAC");
    assert_eq!(r_col0.value(15), "NA");

    let dp1 = metrics().counter(Counter::DevicePipelines).get();
    let r_comp = engine
        .sql("SELECT region, cat, SUM(price * qty) AS rev, COUNT(*) FROM str_sales WHERE qty >= 3 GROUP BY region, cat ORDER BY region DESC, cat ASC")
        .unwrap()
        .into_record_batch();
    assert!(
        metrics().counter(Counter::DevicePipelines).get() > dp1,
        "AggregateOverInput Utf8 GROUP BY with WHERE + computed SUM must fuse onto GPU"
    );
    assert_eq!(r_comp.num_rows(), 16);
    let rc0 = r_comp
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let rc1 = r_comp
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    // DESC on region, ASC on cat: first row must be ("NA", "books").
    assert_eq!((rc0.value(0), rc1.value(0)), ("NA", "books"));

    // 2) Nullable Utf8 key: `COUNT(*)` counts NULL-key rows while `COUNT(tag)` counts 0 for NULL group.
    let null_str_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("tag", ArrowDataType::Utf8, true),
            ArrowField::new("v", ArrowDataType::Int32, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                Some("x"),
                None,
                Some("x"),
                None,
                Some("y"),
            ])) as ArrayRef,
            Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("null_tags", null_str_batch).unwrap();
    let r_cnt_star = engine
        .sql("SELECT tag, SUM(v), COUNT(*) FROM null_tags GROUP BY tag ORDER BY tag NULLS FIRST")
        .unwrap()
        .into_record_batch();
    assert_eq!(r_cnt_star.num_rows(), 3);
    let nt = r_cnt_star
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let nstar = r_cnt_star
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert!(nt.is_null(0));
    assert_eq!(nstar.values(), &[2, 2, 1]);

    let r_cnt_col = engine
        .sql(
            "SELECT tag, COUNT(tag), COUNT(*) FROM null_tags GROUP BY tag ORDER BY tag NULLS FIRST",
        )
        .unwrap()
        .into_record_batch();
    let ncol = r_cnt_col
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(ncol.values(), &[0, 2, 1]);

    // 3) Expression interval bounds propagation (`qty + 10`, `qty & 3`) -> direct-indexed `.shared` path.
    let dp2 = metrics().counter(Counter::DevicePipelines).get();
    let r_expr = engine
        .sql("SELECT qty + 10 AS q_shift, qty & 3 AS q_mask, SUM(price), COUNT(*) FROM str_sales GROUP BY qty + 10, qty & 3 ORDER BY q_shift, q_mask")
        .unwrap()
        .into_record_batch();
    assert!(metrics().counter(Counter::DevicePipelines).get() > dp2);
    assert_eq!(r_expr.num_rows(), 7);

    // 4) 2-pass radix-tiled `.shared` GROUP BY (`r_slots > 131_072`, `n_rows >= 262_144`)
    //    across 2-key and 1-key queries, multi-agg (`SUM`, `AVG`, `MIN`, `MAX`, `COUNT`),
    //    `WHERE` filtering, and empty (`total_survivors == 0`) post-WHERE result.
    let rad_n = 300_000usize;
    let mut expected_rad = HashMap::new();
    let mut rk1 = Vec::with_capacity(rad_n);
    let mut rk2 = Vec::with_capacity(rad_n);
    let mut rvf = Vec::with_capacity(rad_n);
    let mut rvi = Vec::with_capacity(rad_n);
    for i in 0..rad_n {
        let a = (i % 50) as i32;
        let b = ((i * 37) % 4_000) as i32;
        let vf = ((i % 7) + 1) as f64 * 1.5;
        let vi = ((i * 11) % 97) as i32 - 40;
        rk1.push(a);
        rk2.push(b);
        rvf.push(vf);
        rvi.push(vi);
        if a < 40 {
            let e = expected_rad
                .entry((a, b))
                .or_insert((0.0, 0, i32::MAX, i32::MIN, 0));
            e.0 += vf;
            e.1 += vi as i64;
            e.2 = e.2.min(vi);
            e.3 = e.3.max(vi);
            e.4 += 1;
        }
    }
    let rad_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id1", ArrowDataType::Int32, false),
            ArrowField::new("id2", ArrowDataType::Int32, false),
            ArrowField::new("vf", ArrowDataType::Float64, false),
            ArrowField::new("vi", ArrowDataType::Int32, false),
        ])),
        vec![
            Arc::new(Int32Array::from(rk1)) as ArrayRef,
            Arc::new(Int32Array::from(rk2)) as ArrayRef,
            Arc::new(Float64Array::from(rvf)) as ArrayRef,
            Arc::new(Int32Array::from(rvi)) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("rad_tbl", rad_batch).unwrap();

    // `r_slots = 50 * 4001 = 200_050 > 131_072`, `rad_n = 300_000 >= 262_144` -> radix-tiled path!
    let dp3 = metrics().counter(Counter::DevicePipelines).get();
    let r_rad = engine
        .sql("SELECT id1, id2, SUM(vf), SUM(vi), MIN(vi), MAX(vi), AVG(vf), COUNT(*) FROM rad_tbl WHERE id1 < 40 GROUP BY id1, id2")
        .unwrap()
        .into_record_batch();
    assert!(metrics().counter(Counter::DevicePipelines).get() > dp3);
    assert_eq!(r_rad.num_rows(), expected_rad.len());
    let ca = r_rad
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let cb = r_rad
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let csf = r_rad
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let csi = r_rad
        .column(3)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let cmn = r_rad
        .column(4)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let cmx = r_rad
        .column(5)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let cav = r_rad
        .column(6)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let ccn = r_rad
        .column(7)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    for row in 0..r_rad.num_rows() {
        let want = expected_rad[&(ca.value(row), cb.value(row))];
        assert!((csf.value(row) - want.0).abs() < 1e-6);
        assert_eq!(csi.value(row), want.1);
        assert_eq!(cmn.value(row), want.2);
        assert_eq!(cmx.value(row), want.3);
        assert!((cav.value(row) - want.0 / want.4 as f64).abs() < 1e-6);
        assert_eq!(ccn.value(row), want.4);
    }

    let r_rad_i64 = engine
        .sql(
            "SELECT (id1 + 0) AS id1_64, id2, SUM(vf), COUNT(*) \
             FROM rad_tbl WHERE id1 < 40 GROUP BY id1 + 0, id2",
        )
        .unwrap()
        .into_record_batch();
    assert_eq!(r_rad_i64.num_rows(), expected_rad.len());
    let ca64 = r_rad_i64
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let cb64 = r_rad_i64
        .column(1)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let csf64 = r_rad_i64
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let ccn64 = r_rad_i64
        .column(3)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    for row in 0..r_rad_i64.num_rows() {
        let want = expected_rad[&(ca64.value(row) as i32, cb64.value(row))];
        assert!((csf64.value(row) - want.0).abs() < 1e-6);
        assert_eq!(ccn64.value(row), want.4);
    }

    let r_rad_empty = engine
        .sql("SELECT id1, id2, SUM(vf), COUNT(*) FROM rad_tbl WHERE id1 > 999 GROUP BY id1, id2")
        .unwrap()
        .into_record_batch();
    assert_eq!(r_rad_empty.num_rows(), 0);
}

#[test]
#[ignore = "gpu:tier1"]
fn e2e_f64dict_pre_evaluate_and_fixed_point_sum_avg() {
    use craton_bolt::Engine;
    let mut engine = Engine::new().expect("ctx");
    let n = 10_000usize;
    let price_dict = [9.99, 12.50, 25.25, 40.00, 100.10];
    let disc_dict = [0.00, 0.05, 0.10, 0.15];
    let keys: Vec<i32> = (0..n).map(|i| (i % 8) as i32).collect();
    let qty: Vec<i32> = (0..n).map(|i| ((i % 10) + 1) as i32).collect();
    let price: Vec<f64> = (0..n).map(|i| price_dict[i % price_dict.len()]).collect();
    let disc: Vec<f64> = (0..n)
        .map(|i| disc_dict[(i / 3) % disc_dict.len()])
        .collect();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k", ArrowDataType::Int32, false),
        ArrowField::new("qty", ArrowDataType::Int32, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
        ArrowField::new("disc", ArrowDataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(keys.clone())) as ArrayRef,
            Arc::new(Int32Array::from(qty.clone())) as ArrayRef,
            Arc::new(Float64Array::from(price.clone())) as ArrayRef,
            Arc::new(Float64Array::from(disc.clone())) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("fp_t", batch).unwrap();

    // 1) Scalar agg exercising pre_evaluate_f64dict_subtrees
    let scalar_out = engine
        .sql("SELECT SUM(price * 1.07 + 2.5), AVG(price * 0.9) FROM fp_t WHERE price * 1.0 > 10.0")
        .unwrap()
        .into_record_batch();
    let mut exp_scalar_sum = 0.0f64;
    let mut exp_scalar_avg_sum = 0.0f64;
    let mut exp_scalar_cnt = 0usize;
    for &p in &price {
        if p * 1.0 > 10.0 {
            exp_scalar_sum += p * 1.07 + 2.5;
            exp_scalar_avg_sum += p * 0.9;
            exp_scalar_cnt += 1;
        }
    }
    let got_scalar_sum = scalar_out
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    let got_scalar_avg = scalar_out
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert!(
        (got_scalar_sum - exp_scalar_sum).abs() < 1e-5,
        "scalar sum {got_scalar_sum} != {exp_scalar_sum}"
    );
    assert!(
        (got_scalar_avg - (exp_scalar_avg_sum / exp_scalar_cnt as f64)).abs() < 1e-8,
        "scalar avg {got_scalar_avg}"
    );

    // 2) Grouped agg exercising try_rewrite_fixed_point_aggs (SUM & AVG over F64Dict + I32Narrow)
    let grp_out = engine
        .sql("SELECT k, SUM(price * qty * (1.0 - disc)), AVG(price * qty) FROM fp_t GROUP BY k")
        .unwrap()
        .into_record_batch();
    let mut expected_sum: HashMap<i32, f64> = HashMap::new();
    let mut expected_avg_sum: HashMap<i32, f64> = HashMap::new();
    let mut expected_cnt: HashMap<i32, usize> = HashMap::new();
    for i in 0..n {
        let k = keys[i];
        let q = qty[i] as f64;
        *expected_sum.entry(k).or_default() += price[i] * q * (1.0 - disc[i]);
        *expected_avg_sum.entry(k).or_default() += price[i] * q;
        *expected_cnt.entry(k).or_default() += 1;
    }
    let ks = grp_out
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let sums = grp_out
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let avgs = grp_out
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(grp_out.num_rows(), 8);
    for i in 0..grp_out.num_rows() {
        let k = ks.value(i);
        let s = sums.value(i);
        let a = avgs.value(i);
        let exp_s = expected_sum[&k];
        let exp_a = expected_avg_sum[&k] / expected_cnt[&k] as f64;
        assert!((s - exp_s).abs() < 1e-5, "k={k} sum={s} exp={exp_s}");
        assert!((a - exp_a).abs() < 1e-6, "k={k} avg={a} exp={exp_a}");
    }
}
