// SPDX-License-Identifier: AGPL-3.0-only

//! Regression and performance-path tests for PERF-012 (`q7_decimal_settlement`
//! and wider `Decimal128` / resident PTX execution).

use craton_bolt::plan::optimizer::{default_passes, run_to_fixpoint};
use craton_bolt::plan::{
    lower_physical, parse_sql, BinaryOp, DataType, Expr, Field, Literal, LogicalPlan,
    MemTableProvider, Schema,
};

fn sales_provider() -> MemTableProvider {
    let schema = Schema::new(vec![
        Field::new("region_id", DataType::Int32, true),
        Field::new("quantity", DataType::Int32, true),
        Field::new("price", DataType::Float64, true),
        Field::new("unit_margin", DataType::Decimal128(10, 4), true),
    ]);
    MemTableProvider::new().with_table("sales", schema)
}

#[test]
fn pg_bolt_pipeline_lowers_decimal128_float_literal_predicates() {
    let provider = sales_provider();
    for sql in [
        "SELECT SUM(unit_margin * quantity) AS total_margin FROM sales WHERE unit_margin > 1.5000",
        "SELECT SUM(unit_margin * quantity) FROM sales WHERE 1.5000 < unit_margin",
        "SELECT region_id, SUM(unit_margin * quantity) FROM sales WHERE unit_margin >= 1.50005 GROUP BY region_id",
        "SELECT unit_margin FROM sales WHERE unit_margin = 1.50",
        "SELECT unit_margin FROM sales WHERE unit_margin <> 1.50001",
    ] {
        let logical = parse_sql(sql, &provider)
            .unwrap_or_else(|e| panic!("parse_sql failed for `{sql}`: {e}"));
        let optimized = run_to_fixpoint(&default_passes(), logical)
            .unwrap_or_else(|e| panic!("optimizer failed for `{sql}`: {e}"));
        let phys = lower_physical(&optimized)
            .unwrap_or_else(|e| panic!("lower_physical failed for `{sql}`: {e}"));
        assert!(
            !phys.output_schema().fields.is_empty(),
            "expected non-empty output schema for `{sql}`"
        );
    }
}

#[test]
fn programmatic_logical_plan_lowers_decimal128_float_comparison_directly() {
    let schema = Schema::new(vec![
        Field::new("quantity", DataType::Int32, false),
        Field::new("unit_margin", DataType::Decimal128(10, 4), false),
    ]);
    let scan = LogicalPlan::Scan {
        table: "sales".into(),
        projection: None,
        schema,
    };
    let filtered = LogicalPlan::Filter {
        input: Box::new(scan),
        predicate: Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Column("unit_margin".into())),
            right: Box::new(Expr::Literal(Literal::Float64(1.5))),
        },
    };
    let phys = lower_physical(&filtered)
        .expect("direct lower_physical on uncoerced LogicalPlan must coerce literal");
    assert_eq!(phys.output_schema().fields.len(), 2);
}

#[test]
fn decimal128_arithmetic_with_exact_float_literals_lowers() {
    let provider = sales_provider();
    for sql in [
        "SELECT SUM(unit_margin * 1.05) FROM sales WHERE unit_margin + 0.2500 > 1.7500",
        "SELECT 2.50 - unit_margin FROM sales WHERE unit_margin * 1.5 > 3.0",
    ] {
        let logical = parse_sql(sql, &provider)
            .unwrap_or_else(|e| panic!("parse_sql failed for `{sql}`: {e}"));
        logical
            .schema()
            .unwrap_or_else(|e| panic!("schema() failed for `{sql}`: {e}"));
        let optimized = run_to_fixpoint(&default_passes(), logical)
            .unwrap_or_else(|e| panic!("optimizer failed for `{sql}`: {e}"));
        let _phys = lower_physical(&optimized)
            .unwrap_or_else(|e| panic!("lower_physical failed for `{sql}`: {e}"));
    }

    // Mixing Decimal128 with a Float64 COLUMN (not a literal) must still reject.
    let bad = parse_sql("SELECT unit_margin * price FROM sales", &provider)
        .and_then(|p| p.schema().and_then(|_| lower_physical(&p)));
    assert!(
        bad.is_err(),
        "Decimal128 * Float64 column must still require explicit CAST"
    );
}

#[test]
#[ignore = "gpu:tier1"]
fn gpu_scalar_decimal128_settlement_and_overflow_contracts() {
    use std::sync::Arc;

    use arrow_array::{
        Array, ArrayRef, Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    };
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
    use craton_bolt::Engine;

    // Parquet-like schema: all fields declared `nullable = true` with `null_count == 0`.
    let margins = Decimal128Array::from(vec![
        12_500_i128, // 1.2500 (filtered out by > 1.5000)
        15_000_i128, // 1.5000 (filtered out by > 1.5000)
        15_001_i128, // 1.5001 * 2 = 30_002
        25_000_i128, // 2.5000 * 4 = 100_000
        -5_000_i128, // -0.5000 (filtered out)
        40_000_i128, // 4.0000 * 3 = 120_000
    ])
    .with_precision_and_scale(10, 4)
    .unwrap();
    let quantities = Int32Array::from(vec![10, 5, 2, 4, 8, 3]);
    let big_ints = Int64Array::from(vec![0, 0, i64::MAX, 1, 0, 0]);

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("unit_margin", ArrowDataType::Decimal128(10, 4), true),
        ArrowField::new("quantity", ArrowDataType::Int32, true),
        ArrowField::new("big_int", ArrowDataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(margins) as ArrayRef,
            Arc::new(quantities) as ArrayRef,
            Arc::new(big_ints) as ArrayRef,
        ],
    )
    .unwrap();

    let mut engine = Engine::new().unwrap();
    engine.register_table("sales", batch).unwrap();

    // 1. Filtered q7 + MIN + MAX + AVG + COUNT(*) in one fused pass.
    let res = engine
        .sql(
            "SELECT SUM(unit_margin * quantity) AS margin_total, \
                    MIN(unit_margin) AS min_m, \
                    MAX(unit_margin) AS max_m, \
                    AVG(unit_margin) AS avg_m, \
                    COUNT(*) AS cnt \
             FROM sales WHERE unit_margin > 1.5000",
        )
        .unwrap()
        .into_record_batch();
    assert_eq!(res.num_rows(), 1);
    let sum_col = res
        .column(0)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap();
    assert_eq!(sum_col.data_type(), &ArrowDataType::Decimal128(38, 4));
    assert_eq!(sum_col.value(0), 30_002 + 100_000 + 120_000);

    let min_col = res
        .column(1)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap();
    assert_eq!(min_col.value(0), 15_001);
    let max_col = res
        .column(2)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap();
    assert_eq!(max_col.value(0), 40_000);
    let avg_col = res
        .column(3)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let expected_avg = (1.5001 + 2.5000 + 4.0000) / 3.0;
    assert!((avg_col.value(0) - expected_avg).abs() < 1e-12);
    let cnt_col = res.column(4).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(cnt_col.value(0), 3);

    // 2. Empty-survivor predicate returns SQL NULL for SUM/MIN/MAX/AVG and 0 for COUNT(*).
    let empty = engine
        .sql(
            "SELECT SUM(unit_margin * quantity), MIN(unit_margin), MAX(unit_margin), AVG(unit_margin), COUNT(*) \
             FROM sales WHERE unit_margin > 999.0000",
        )
        .unwrap()
        .into_record_batch();
    assert!(empty.column(0).is_null(0));
    assert!(empty.column(1).is_null(0));
    assert!(empty.column(2).is_null(0));
    assert!(empty.column(3).is_null(0));
    assert_eq!(
        empty
            .column(4)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        0
    );

    // 3. Bare-column AVG(Decimal128) + SUM/MIN/MAX(Decimal128) without WHERE.
    let bare = engine
        .sql("SELECT SUM(unit_margin), MIN(unit_margin), MAX(unit_margin), AVG(unit_margin) FROM sales")
        .unwrap()
        .into_record_batch();
    assert_eq!(
        bare.column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        12_500 + 15_000 + 15_001 + 25_000 - 5_000 + 40_000
    );
    let expected_bare_avg = (1.25 + 1.5 + 1.5001 + 2.5 - 0.5 + 4.0) / 6.0;
    assert!(
        (bare
            .column(3)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0)
            - expected_bare_avg)
            .abs()
            < 1e-12
    );

    // 4. Filtered SUM(Int64) overflow must raise BoltError::Type("SUM(integer) overflow..."), never wrap.
    let err = engine
        .sql("SELECT SUM(big_int) FROM sales WHERE unit_margin > 1.5000")
        .expect_err("filtered resident SUM(Int64) overflow must error");
    assert!(
        err.to_string().contains("SUM(integer) overflow"),
        "unexpected error: {err}"
    );

    // 5. Filtered resident SUM(Decimal128) overflow (within a single block!) must raise precision overflow.
    let huge = 10_i128.pow(38) - 1;
    let ov_arr = Decimal128Array::from(vec![huge, huge])
        .with_precision_and_scale(38, 0)
        .unwrap();
    let ov_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("d", ArrowDataType::Decimal128(38, 0), false),
            ArrowField::new("k", ArrowDataType::Int32, false),
        ])),
        vec![
            Arc::new(ov_arr) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("ov_dec", ov_batch).unwrap();
    let dec_err = engine
        .sql("SELECT SUM(d) FROM ov_dec WHERE k > 0")
        .expect_err("filtered resident SUM(Decimal128) overflow must error");
    assert!(
        dec_err
            .to_string()
            .contains("SUM(Decimal128) precision overflow"),
        "unexpected error: {dec_err}"
    );
}

#[test]
#[ignore = "gpu:tier1"]
fn gpu_grouped_decimal128_high_contention_overflow_and_sentinel() {
    use std::sync::Arc;

    use arrow_array::{
        Array, ArrayRef, Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    };
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
    use craton_bolt::metrics::{metrics, Counter};
    use craton_bolt::Engine;

    // 100,000 rows hitting 4 groups (25,000 rows/group >> old 1,024 spinlock limit).
    let n = 100_000usize;
    let mut regions = Vec::with_capacity(n);
    let mut margins = Vec::with_capacity(n);
    let mut quantities = Vec::with_capacity(n);
    let mut big_qtys = Vec::with_capacity(n);

    let mut exp_sum = [0i128; 4];
    let mut exp_min = [i128::MAX; 4];
    let mut exp_max = [i128::MIN; 4];
    let mut exp_avg_sum = [0.0f64; 4];
    let mut exp_big_sum = [0i64; 4];
    let mut exp_cnt = [0i64; 4];

    for i in 0..n {
        let g = ((i / 2) % 4) as i32;
        // Alternate below/above 1.5000 (15_000): odd indices survive `> 1.5000`.
        let m: i128 = if i % 2 == 0 {
            10_000 + (i % 500) as i128
        } else {
            15_001 + ((i * 7) % 25_000) as i128
        };
        let q: i32 = ((i % 9) + 1) as i32;
        let bq: i64 = (i % 13) as i64 * 100;
        regions.push(g);
        margins.push(m);
        quantities.push(q);
        big_qtys.push(bq);

        if m > 15_000 {
            let gi = g as usize;
            exp_sum[gi] += m * (q as i128);
            exp_min[gi] = exp_min[gi].min(m);
            exp_max[gi] = exp_max[gi].max(m);
            exp_avg_sum[gi] += (m as f64) / 10_000.0;
            exp_big_sum[gi] += bq;
            exp_cnt[gi] += 1;
        }
    }

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, true),
        ArrowField::new("unit_margin", ArrowDataType::Decimal128(10, 4), true),
        ArrowField::new("quantity", ArrowDataType::Int32, true),
        ArrowField::new("big_qty", ArrowDataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(regions)) as ArrayRef,
            Arc::new(
                Decimal128Array::from(margins)
                    .with_precision_and_scale(10, 4)
                    .unwrap(),
            ) as ArrayRef,
            Arc::new(Int32Array::from(quantities)) as ArrayRef,
            Arc::new(Int64Array::from(big_qtys)) as ArrayRef,
        ],
    )
    .unwrap();

    let mut engine = Engine::new().unwrap();
    engine.register_table("sales_gb", batch).unwrap();

    let sql = "SELECT region_id, \
                      SUM(unit_margin * quantity) AS total_margin, \
                      MIN(unit_margin) AS min_m, \
                      MAX(unit_margin) AS max_m, \
                      AVG(unit_margin) AS avg_m, \
                      SUM(big_qty) AS sum_bq, \
                      COUNT(*) AS cnt \
               FROM sales_gb \
               WHERE unit_margin > 1.5000 \
               GROUP BY region_id \
               ORDER BY region_id";

    // 1a. Resident single-pass fused GROUP BY (must increment DevicePipelines).
    let dp_before = metrics().counter(Counter::DevicePipelines).get();
    let res = engine.sql(sql).unwrap().into_record_batch();
    let dp_after = metrics().counter(Counter::DevicePipelines).get();
    assert!(
        dp_after > dp_before,
        "expected grouped Decimal128 + SUM(Int64) to run on VRAM-resident fused GROUP BY ({dp_before} -> {dp_after})"
    );
    assert_eq!(res.num_rows(), 4);
    for g in 0..4 {
        assert_eq!(
            res.column(1)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_sum[g]
        );
        assert_eq!(
            res.column(2)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_min[g]
        );
        assert_eq!(
            res.column(3)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_max[g]
        );
        let got_avg = res
            .column(4)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(g);
        let want_avg = exp_avg_sum[g] / (exp_cnt[g] as f64);
        assert!(
            (got_avg - want_avg).abs() < 1e-9,
            "group {g}: {got_avg} vs {want_avg}"
        );
        assert_eq!(
            res.column(5)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(g),
            exp_big_sum[g]
        );
        assert_eq!(
            res.column(6)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(g),
            exp_cnt[g]
        );
    }

    // 1b. Force classic `compile_groupby_decimal_kernel` (`BOLT_DEVICE_PIPELINE=0`):
    //     must ALSO complete with 0 dropped rows under 25,000-row/group contention!
    std::env::set_var("BOLT_DEVICE_PIPELINE", "0");
    let classic_res = engine.sql(sql);
    std::env::remove_var("BOLT_DEVICE_PIPELINE");
    let classic = classic_res
        .expect("classic grouped Decimal128 kernel must not drop rows under contention")
        .into_record_batch();
    assert_eq!(classic.num_rows(), 4);
    for g in 0..4 {
        assert_eq!(
            classic
                .column(1)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_sum[g]
        );
        assert_eq!(
            classic
                .column(2)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_min[g]
        );
        assert_eq!(
            classic
                .column(3)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_max[g]
        );
    }

    // 1c. Bare-column resident grouped Decimal128 (`pre = None` -> `try_execute_groupby_resident`).
    let dp_b0 = metrics().counter(Counter::DevicePipelines).get();
    let bare_gb = engine
        .sql("SELECT region_id, SUM(unit_margin), MIN(unit_margin), MAX(unit_margin), AVG(unit_margin), SUM(big_qty) FROM sales_gb GROUP BY region_id ORDER BY region_id")
        .unwrap()
        .into_record_batch();
    let dp_b1 = metrics().counter(Counter::DevicePipelines).get();
    assert!(
        dp_b1 > dp_b0,
        "bare grouped Decimal128 must execute on resident fused path"
    );
    assert_eq!(bare_gb.num_rows(), 4);

    // 2. Grouped SUM(Decimal128) & SUM(Int64) overflow on resident fused GROUP BY.
    let huge = 10_i128.pow(38) - 1;
    let ov_gb = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("g", ArrowDataType::Int32, false),
            ArrowField::new("d", ArrowDataType::Decimal128(38, 0), false),
            ArrowField::new("bi", ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2])) as ArrayRef,
            Arc::new(
                Decimal128Array::from(vec![huge, huge, 5])
                    .with_precision_and_scale(38, 0)
                    .unwrap(),
            ) as ArrayRef,
            Arc::new(Int64Array::from(vec![i64::MAX, 1, 5])) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("ov_gb", ov_gb).unwrap();
    let e_dec = engine
        .sql("SELECT g, SUM(d) FROM ov_gb GROUP BY g")
        .expect_err("resident grouped SUM(Decimal128) overflow must error");
    assert!(e_dec
        .to_string()
        .contains("SUM(Decimal128) precision overflow"));
    let e_i64 = engine
        .sql("SELECT g, SUM(bi) FROM ov_gb GROUP BY g")
        .expect_err("resident grouped SUM(Int64) overflow must error");
    assert!(e_i64.to_string().contains("SUM(integer) overflow"));

    // 3. Sentinel group key (`i64::MIN`) with Decimal128 SUM/MIN/MAX.
    let sent_gb = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowDataType::Int64, false),
            ArrowField::new("d", ArrowDataType::Decimal128(10, 2), false),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![i64::MIN, i64::MIN, 7])) as ArrayRef,
            Arc::new(
                Decimal128Array::from(vec![125_i128, 275_i128, 50_i128])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("sent_gb", sent_gb).unwrap();
    let sent_res = engine
        .sql("SELECT k, SUM(d), MIN(d), MAX(d) FROM sent_gb GROUP BY k ORDER BY k")
        .expect("sentinel i64::MIN GROUP BY with Decimal128 aggregates must succeed")
        .into_record_batch();
    assert_eq!(sent_res.num_rows(), 2);
    assert_eq!(
        sent_res
            .column(1)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        400
    );
}

#[test]
#[ignore = "gpu: verifies 8-byte narrow i64 VRAM storage and PTX sign-extension for Decimal128(p <= 18)"]
fn decimal64_narrow_storage_for_precision_le_18() {
    use arrow_array::{ArrayRef, Decimal128Array, Int32Array, RecordBatch};
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
    use craton_bolt::exec::gpu_table::{GpuColumn, GpuColumnData};
    use craton_bolt::Engine;
    use std::sync::Arc;

    let mut engine = Engine::new().unwrap();
    let n = 1024usize;
    let narrow_vals: Vec<i128> = (0..n)
        .map(|i| {
            let signed = (i as i128) - 512;
            signed * 12_345 // negative, zero, and positive scaled values
        })
        .collect();
    let wide_vals: Vec<i128> = (0..n).map(|i| (1_i128 << 70) + (i as i128)).collect();

    let narrow_arr = Decimal128Array::from(narrow_vals.clone())
        .with_precision_and_scale(10, 4)
        .unwrap();
    let wide_arr = Decimal128Array::from(wide_vals.clone())
        .with_precision_and_scale(38, 4)
        .unwrap();

    // 1. Storage layout contract: p <= 18 uses 1 u64 (8 B) per row; p > 18 uses 2 u64s (16 B) per row.
    let col_narrow =
        GpuColumn::upload("d10".into(), &narrow_arr, DataType::Decimal128(10, 4)).unwrap();
    let col_wide = GpuColumn::upload("d38".into(), &wide_arr, DataType::Decimal128(38, 4)).unwrap();
    match &col_narrow.data {
        GpuColumnData::Decimal128 { values, .. } => assert_eq!(values.len(), n),
        _ => panic!("expected Decimal128 storage variant"),
    }
    match &col_wide.data {
        GpuColumnData::Decimal128 { values, .. } => assert_eq!(values.len(), n * 2),
        _ => panic!("expected Decimal128 storage variant"),
    }

    // 2. End-to-end projection, filter, scalar agg, and GROUP BY across negative/positive narrow + wide decimals.
    let keys: Vec<i32> = (0..n).map(|i| (i % 4) as i32).collect();
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowDataType::Int32, false),
            ArrowField::new("d10", ArrowDataType::Decimal128(10, 4), false),
            ArrowField::new("d38", ArrowDataType::Decimal128(38, 4), false),
        ])),
        vec![
            Arc::new(Int32Array::from(keys)) as ArrayRef,
            Arc::new(narrow_arr) as ArrayRef,
            Arc::new(wide_arr) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("dec_mix", batch).unwrap();

    // Filtered projection over negative narrow decimals (exercises scan_kernel + ptx_gen LoadColumn128 sign extension).
    let proj = engine
        .sql("SELECT d10 FROM dec_mix WHERE d10 < -1.0000 ORDER BY d10 LIMIT 3")
        .unwrap()
        .into_record_batch();
    assert_eq!(proj.num_rows(), 3);
    assert_eq!(
        proj.column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        -512 * 12_345
    );

    // Scalar + grouped aggregates mixing narrow d10 and wide d38.
    let exp_d10_neg_sum: i128 = narrow_vals.iter().copied().filter(|&v| v < -10_000).sum();
    let sc = engine
        .sql("SELECT SUM(d10), MIN(d10), MAX(d10), SUM(d38) FROM dec_mix WHERE d10 < -1.0000")
        .unwrap()
        .into_record_batch();
    assert_eq!(
        sc.column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        exp_d10_neg_sum
    );

    let gb = engine
        .sql("SELECT k, SUM(d10), MIN(d10), MAX(d10), SUM(d38) FROM dec_mix GROUP BY k ORDER BY k")
        .unwrap()
        .into_record_batch();
    assert_eq!(gb.num_rows(), 4);
    let exp_g0_d10: i128 = (0..n).step_by(4).map(|i| narrow_vals[i]).sum();
    let exp_g0_d38: i128 = (0..n).step_by(4).map(|i| wide_vals[i]).sum();
    assert_eq!(
        gb.column(1)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        exp_g0_d10
    );
    assert_eq!(
        gb.column(4)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        exp_g0_d38
    );
}

#[test]
#[ignore = "gpu: verifies resident multi-aggregate scalar execution packs heterogeneous partials into one buffer + one pinned D2H"]
fn resident_scalar_multi_agg_packs_into_single_pinned_transfer() {
    use arrow_array::{
        ArrayRef, Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    };
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
    use craton_bolt::{pool_stats, Engine};
    use std::sync::Arc;

    let mut engine = Engine::new().unwrap();
    // 131_072 rows -> 512 blocks: heterogeneous widths (4B, 8B, 16B, 24B per block) would
    // hit 4 distinct pool size classes if allocated separately instead of packed into 1 buffer.
    let n = 131_072usize;
    let i32s: Vec<i32> = (0..n).map(|i| (i % 1000) as i32 - 400).collect();
    let i64s: Vec<i64> = (0..n).map(|i| (i as i64) * 3 - 50_000).collect();
    let f32s: Vec<f32> = (0..n).map(|i| (i % 250) as f32 * 0.5).collect();
    let decs: Vec<i128> = (0..n).map(|i| ((i % 500) as i128) * 100 + 1).collect();

    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a32", ArrowDataType::Int32, false),
            ArrowField::new("a64", ArrowDataType::Int64, false),
            ArrowField::new("f32", ArrowDataType::Float32, false),
            ArrowField::new("dec", ArrowDataType::Decimal128(10, 2), false),
        ])),
        vec![
            Arc::new(Int32Array::from(i32s.clone())) as ArrayRef,
            Arc::new(Int64Array::from(i64s.clone())) as ArrayRef,
            Arc::new(Float32Array::from(f32s.clone())) as ArrayRef,
            Arc::new(
                Decimal128Array::from(decs.clone())
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("multi_sc", batch).unwrap();
    // Warm resident GpuTable upload first so `pool_stats()` measures only query-time scratch allocs.
    let _ = engine.sql("SELECT COUNT(*) FROM multi_sc").unwrap();

    let b_before = pool_stats().bucket_count;
    let res = engine
        .sql(
            "SELECT COUNT(*), MIN(a32), MAX(a64), MIN(f32), SUM(a64), SUM(dec), MIN(dec), MAX(dec), AVG(dec) \
             FROM multi_sc WHERE a32 >= 0",
        )
        .unwrap()
        .into_record_batch();
    let b_after = pool_stats().bucket_count;
    assert!(
        b_after.saturating_sub(b_before) <= 1,
        "expected single packed scratch buffer (<=1 new pool bucket), saw {b_before} -> {b_after}"
    );

    let mut exp_cnt = 0i64;
    let mut exp_min32 = i32::MAX;
    let mut exp_max64 = i64::MIN;
    let mut exp_minf32 = f32::INFINITY;
    let mut exp_sum64 = 0i64;
    let mut exp_sumdec = 0i128;
    let mut exp_mindec = i128::MAX;
    let mut exp_maxdec = i128::MIN;
    for i in 0..n {
        if i32s[i] >= 0 {
            exp_cnt += 1;
            exp_min32 = exp_min32.min(i32s[i]);
            exp_max64 = exp_max64.max(i64s[i]);
            exp_minf32 = exp_minf32.min(f32s[i]);
            exp_sum64 += i64s[i];
            exp_sumdec += decs[i];
            exp_mindec = exp_mindec.min(decs[i]);
            exp_maxdec = exp_maxdec.max(decs[i]);
        }
    }
    assert_eq!(
        res.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        exp_cnt
    );
    assert_eq!(
        res.column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0),
        exp_min32
    );
    assert_eq!(
        res.column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        exp_max64
    );
    assert_eq!(
        res.column(3)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .value(0),
        exp_minf32
    );
    assert_eq!(
        res.column(4)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        exp_sum64
    );
    assert_eq!(
        res.column(5)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        exp_sumdec
    );
    assert_eq!(
        res.column(6)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        exp_mindec
    );
    assert_eq!(
        res.column(7)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        exp_maxdec
    );
    let got_avg = res
        .column(8)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    let want_avg = (exp_sumdec as f64 / 100.0) / (exp_cnt as f64);
    assert!((got_avg - want_avg).abs() < 1e-6, "{got_avg} vs {want_avg}");
}

#[test]
#[ignore = "gpu: verifies warp-coalesced fused and direct GROUP BY across skewed, single-group, and float NaN edge cases"]
fn warp_coalesced_groupby_matches_exact_across_all_agg_types() {
    use arrow_array::{
        ArrayRef, Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    };
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
    use craton_bolt::Engine;
    use std::sync::Arc;

    let mut engine = Engine::new().unwrap();
    let n = 8192usize;

    // Group keys:
    // - `k_single`: 1 group (maximum 32-lane warp coalescing on every warp)
    // - `k_skew`: 75% key 0, 25% spread across 1..2048 (exercises direct_groupby with shmem_slots = None AND mixed peer counts)
    // - `k_sparse`: wide Int64 domain (> DIRECT_MAX_SLOTS) so open-addressing `compile_fused_groupby_kernel` runs with mixed collisions
    let k_single: Vec<i32> = vec![7; n];
    let k_skew: Vec<i32> = (0..n)
        .map(|i| {
            if i % 4 != 3 {
                0
            } else {
                1 + ((i / 4) % 2047) as i32
            }
        })
        .collect();
    let k_sparse: Vec<i64> = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                0
            } else {
                ((i % 7) as i64) * 10_000_000
            }
        })
        .collect();

    let v_i32: Vec<i32> = (0..n).map(|i| (i as i32) * 3 - 5000).collect();
    let v_i64: Vec<i64> = (0..n).map(|i| (i as i64 - 4096) * 1_000_000_000).collect();
    let v_f32: Vec<f32> = (0..n)
        .map(|i| {
            if i == 17 {
                f32::NAN
            } else {
                (i as f32) * 0.5 - 100.0
            }
        })
        .collect();
    let v_f64: Vec<f64> = (0..n)
        .map(|i| {
            if i == 33 {
                f64::NAN
            } else {
                (i as f64) * 1.25 - 250.0
            }
        })
        .collect();
    let v_dec10: Vec<i128> = (0..n).map(|i| (i as i128 - 4096) * 10_005).collect();
    let v_dec38: Vec<i128> = (0..n)
        .map(|i| ((i as i128) - 4096) * (1_i128 << 66) + (i as i128))
        .collect();

    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k_single", ArrowDataType::Int32, false),
            ArrowField::new("k_skew", ArrowDataType::Int32, false),
            ArrowField::new("k_sparse", ArrowDataType::Int64, false),
            ArrowField::new("vi32", ArrowDataType::Int32, false),
            ArrowField::new("vi64", ArrowDataType::Int64, false),
            ArrowField::new("vf32", ArrowDataType::Float32, false),
            ArrowField::new("vf64", ArrowDataType::Float64, false),
            ArrowField::new("dec10", ArrowDataType::Decimal128(18, 4), false),
            ArrowField::new("dec38", ArrowDataType::Decimal128(38, 4), false),
        ])),
        vec![
            Arc::new(Int32Array::from(k_single)) as ArrayRef,
            Arc::new(Int32Array::from(k_skew.clone())) as ArrayRef,
            Arc::new(Int64Array::from(k_sparse.clone())) as ArrayRef,
            Arc::new(Int32Array::from(v_i32.clone())) as ArrayRef,
            Arc::new(Int64Array::from(v_i64.clone())) as ArrayRef,
            Arc::new(Float32Array::from(v_f32.clone())) as ArrayRef,
            Arc::new(Float64Array::from(v_f64.clone())) as ArrayRef,
            Arc::new(
                Decimal128Array::from(v_dec10.clone())
                    .with_precision_and_scale(18, 4)
                    .unwrap(),
            ) as ArrayRef,
            Arc::new(
                Decimal128Array::from(v_dec38.clone())
                    .with_precision_and_scale(38, 4)
                    .unwrap(),
            ) as ArrayRef,
        ],
    )
    .unwrap();
    engine.register_table("wc_t", batch).unwrap();

    // 1. Open-addressing fused GROUP BY (`k_sparse` has span 60M > DIRECT_MAX_SLOTS, plus Decimal128 Min/Max).
    let res_sparse = engine
        .sql(
            "SELECT k_sparse, COUNT(*), SUM(vi32), SUM(vi64), MIN(vf32), MAX(vf32), \
             MIN(vf64), MAX(vf64), SUM(dec10), SUM(dec38), MIN(dec38), MAX(dec38) \
             FROM wc_t WHERE vi32 > -4000 GROUP BY k_sparse ORDER BY k_sparse",
        )
        .unwrap()
        .into_record_batch();

    let mut groups: std::collections::BTreeMap<i64, Vec<usize>> = std::collections::BTreeMap::new();
    for i in 0..n {
        if v_i32[i] > -4000 {
            groups.entry(k_sparse[i]).or_default().push(i);
        }
    }
    assert_eq!(res_sparse.num_rows(), groups.len());
    let pg_cmp_f32 = |a: &f32, b: &f32| match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => a.partial_cmp(b).unwrap(),
    };
    let pg_cmp_f64 = |a: &f64, b: &f64| match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => a.partial_cmp(b).unwrap(),
    };

    for (row_idx, (&gk, idxs)) in groups.iter().enumerate() {
        assert_eq!(
            res_sparse
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(row_idx),
            gk
        );
        assert_eq!(
            res_sparse
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(row_idx),
            idxs.len() as i64
        );
        let sum32: i64 = idxs.iter().map(|&i| v_i32[i] as i64).sum();
        assert_eq!(
            res_sparse
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(row_idx),
            sum32
        );
        let sum64: i64 = idxs.iter().map(|&i| v_i64[i]).sum();
        assert_eq!(
            res_sparse
                .column(3)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(row_idx),
            sum64
        );
        let exp_min_f32 = idxs.iter().map(|&i| v_f32[i]).min_by(pg_cmp_f32).unwrap();
        let exp_max_f32 = idxs.iter().map(|&i| v_f32[i]).max_by(pg_cmp_f32).unwrap();
        let got_min_f32 = res_sparse
            .column(4)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .value(row_idx);
        let got_max_f32 = res_sparse
            .column(5)
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .value(row_idx);
        assert_eq!(got_min_f32.is_nan(), exp_min_f32.is_nan());
        if !exp_min_f32.is_nan() {
            assert_eq!(got_min_f32, exp_min_f32);
        }
        assert_eq!(got_max_f32.is_nan(), exp_max_f32.is_nan());
        if !exp_max_f32.is_nan() {
            assert_eq!(got_max_f32, exp_max_f32);
        }

        let exp_min_f64 = idxs.iter().map(|&i| v_f64[i]).min_by(pg_cmp_f64).unwrap();
        let exp_max_f64 = idxs.iter().map(|&i| v_f64[i]).max_by(pg_cmp_f64).unwrap();
        let got_min_f64 = res_sparse
            .column(6)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(row_idx);
        let got_max_f64 = res_sparse
            .column(7)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(row_idx);
        assert_eq!(got_min_f64.is_nan(), exp_min_f64.is_nan());
        if !exp_min_f64.is_nan() {
            assert_eq!(got_min_f64, exp_min_f64);
        }
        assert_eq!(got_max_f64.is_nan(), exp_max_f64.is_nan());
        if !exp_max_f64.is_nan() {
            assert_eq!(got_max_f64, exp_max_f64);
        }

        let sum_d10: i128 = idxs.iter().map(|&i| v_dec10[i]).sum();
        let sum_d38: i128 = idxs.iter().map(|&i| v_dec38[i]).sum();
        let min_d38: i128 = idxs.iter().map(|&i| v_dec38[i]).min().unwrap();
        let max_d38: i128 = idxs.iter().map(|&i| v_dec38[i]).max().unwrap();
        assert_eq!(
            res_sparse
                .column(8)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(row_idx),
            sum_d10
        );
        assert_eq!(
            res_sparse
                .column(9)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(row_idx),
            sum_d38
        );
        assert_eq!(
            res_sparse
                .column(10)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(row_idx),
            min_d38
        );
        assert_eq!(
            res_sparse
                .column(11)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(row_idx),
            max_d38
        );
    }

    // 2. Direct-indexed GROUP BY with `shmem_slots = None` (`k_skew` has 2048 slots > 1024).
    let res_skew = engine
        .sql("SELECT k_skew, COUNT(*), SUM(vi64), SUM(dec10) FROM wc_t GROUP BY k_skew ORDER BY k_skew LIMIT 1")
        .unwrap()
        .into_record_batch();
    let skew0_cnt = k_skew.iter().filter(|&&k| k == 0).count() as i64;
    let skew0_sum64: i64 = (0..n).filter(|&i| k_skew[i] == 0).map(|i| v_i64[i]).sum();
    let skew0_sumd10: i128 = (0..n).filter(|&i| k_skew[i] == 0).map(|i| v_dec10[i]).sum();
    assert_eq!(
        res_skew
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        skew0_cnt
    );
    assert_eq!(
        res_skew
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        skew0_sum64
    );
    assert_eq!(
        res_skew
            .column(3)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        skew0_sumd10
    );
}

#[test]
#[ignore = "gpu: verifies fused resident scalar and GROUP BY kernels execute columns with real NULLs on device"]
fn resident_fused_kernels_execute_nullable_columns_on_device() {
    use arrow_array::{
        Array, ArrayRef, BooleanArray, Decimal128Array, Float64Array, Int32Array, Int64Array,
        RecordBatch,
    };
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
    use craton_bolt::exec::gpu_table::GpuTable;
    use craton_bolt::metrics::{metrics, Counter};
    use craton_bolt::plan::physical_plan::populate_input_validity;
    use craton_bolt::Engine;
    use std::sync::Arc;

    let mut engine = Engine::new().unwrap();
    let n = 512usize;

    // 4 groups:
    // - k = 0: mixed valid + NULLs
    // - k = 1: valid f64::NAN + NULLs (tests non-null NaN vs SQL NULL distinction)
    // - k = 2: ALL value columns are NULL (tests all-NULL group -> SQL NULL while COUNT(*) > 0, COUNT(col) == 0)
    // - k = 3: all non-null values
    let keys: Vec<i32> = (0..n).map(|i| (i % 4) as i32).collect();
    let vi32: Vec<Option<i32>> = (0..n)
        .map(|i| match i % 4 {
            2 => None,
            0 if i % 8 == 0 => None,
            _ => Some((i as i32) * 2 - 100),
        })
        .collect();
    let vi64: Vec<Option<i64>> = (0..n)
        .map(|i| match i % 4 {
            2 => None,
            0 if i % 12 == 0 => None,
            _ => Some((i as i64 - 200) * 10_000),
        })
        .collect();
    let vf64: Vec<Option<f64>> = (0..n)
        .map(|i| match i % 4 {
            2 => None,
            1 => {
                if i % 8 == 1 {
                    Some(f64::NAN)
                } else {
                    None
                }
            }
            0 if i % 16 == 0 => None,
            _ => Some(i as f64 * 1.5),
        })
        .collect();
    let dec10: Vec<Option<i128>> = (0..n)
        .map(|i| match i % 4 {
            2 => None,
            0 if i % 8 == 4 => None,
            _ => Some((i as i128 - 256) * 1250),
        })
        .collect();
    let dec38: Vec<Option<i128>> = (0..n)
        .map(|i| match i % 4 {
            2 => None,
            0 if i % 8 == 4 => None,
            _ => Some(((i as i128) - 256) * (1_i128 << 65) + 7),
        })
        .collect();
    let flag: Vec<Option<bool>> = (0..n)
        .map(|i| if i % 9 == 0 { None } else { Some(i % 5 != 0) })
        .collect();

    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowDataType::Int32, false),
            ArrowField::new("vi32", ArrowDataType::Int32, true),
            ArrowField::new("vi64", ArrowDataType::Int64, true),
            ArrowField::new("vf64", ArrowDataType::Float64, true),
            ArrowField::new("dec10", ArrowDataType::Decimal128(10, 4), true),
            ArrowField::new("dec38", ArrowDataType::Decimal128(38, 4), true),
            ArrowField::new("flag", ArrowDataType::Boolean, true),
        ])),
        vec![
            Arc::new(Int32Array::from(keys.clone())) as ArrayRef,
            Arc::new(Int32Array::from(vi32.clone())) as ArrayRef,
            Arc::new(Int64Array::from(vi64.clone())) as ArrayRef,
            Arc::new(Float64Array::from(vf64.clone())) as ArrayRef,
            Arc::new(
                Decimal128Array::from(dec10.clone())
                    .with_precision_and_scale(10, 4)
                    .unwrap(),
            ) as ArrayRef,
            Arc::new(
                Decimal128Array::from(dec38.clone())
                    .with_precision_and_scale(38, 4)
                    .unwrap(),
            ) as ArrayRef,
            Arc::new(BooleanArray::from(flag.clone())) as ArrayRef,
        ],
    )
    .unwrap();

    let gpu_table = GpuTable::from_record_batch(&batch).unwrap();
    engine.register_table("null_res_t", batch).unwrap();
    // Warm resident table upload before checking DevicePipelines deltas.
    let _ = engine.sql("SELECT COUNT(*) FROM null_res_t").unwrap();

    let provider = MemTableProvider::new().with_table(
        "null_res_t",
        Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("vi32", DataType::Int32, true),
            Field::new("vi64", DataType::Int64, true),
            Field::new("vf64", DataType::Float64, true),
            Field::new("dec10", DataType::Decimal128(10, 4), true),
            Field::new("dec38", DataType::Decimal128(38, 4), true),
            Field::new("flag", DataType::Bool, true),
        ]),
    );
    let compile_phys = |sql: &str| {
        let logical =
            run_to_fixpoint(&default_passes(), parse_sql(sql, &provider).unwrap()).unwrap();
        let mut phys = lower_physical(&logical).unwrap();
        populate_input_validity(&mut phys, &provider);
        phys
    };

    // 1. Filtered resident scalar aggregate with nullable WHERE + nullable arithmetic + Decimal128.
    let phys_sc = compile_phys(
        "SELECT COUNT(*), COUNT(vi64), SUM(vi64 + CAST(vi32 AS BIGINT)), \
         SUM(dec10), MIN(dec38), MAX(dec38), AVG(dec10) \
         FROM null_res_t WHERE flag IS NOT NULL AND vi32 > -50",
    );
    let sc_res =
        craton_bolt::exec::agg_with_pre::try_execute_resident(&phys_sc, &gpu_table, &|_| None)
            .unwrap()
            .expect("nullable scalar aggregate with WHERE must run on resident GPU fast path");
    let surv_idxs: Vec<usize> = (0..n)
        .filter(|&i| flag[i].is_some() && vi32[i].is_some_and(|v| v > -50))
        .collect();
    assert_eq!(
        sc_res
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        surv_idxs.len() as i64
    );
    let exp_cnt_vi64 = surv_idxs.iter().filter(|&&i| vi64[i].is_some()).count() as i64;
    assert_eq!(
        sc_res
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        exp_cnt_vi64
    );
    let exp_sum_expr: i64 = surv_idxs
        .iter()
        .filter_map(|&i| Some(vi64[i]? + vi32[i]? as i64))
        .sum();
    assert_eq!(
        sc_res
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        exp_sum_expr
    );
    let exp_sum_d10: i128 = surv_idxs.iter().filter_map(|&i| dec10[i]).sum();
    let cnt_d10 = surv_idxs.iter().filter(|&&i| dec10[i].is_some()).count();
    assert_eq!(
        sc_res
            .column(3)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .unwrap()
            .value(0),
        exp_sum_d10
    );
    let got_avg_d10 = sc_res
        .column(6)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    let want_avg_d10 = (exp_sum_d10 as f64 / 10_000.0) / (cnt_d10 as f64);
    assert!((got_avg_d10 - want_avg_d10).abs() < 1e-6);

    // 2. All-NULL surviving rows (`k = 2`) must yield SQL NULL for SUM/MIN/MAX/AVG and 0 for COUNT(col).
    let phys_all_null = compile_phys(
        "SELECT COUNT(*), COUNT(dec10), SUM(vi64), MIN(vf64), SUM(dec10), MAX(dec38), AVG(dec10) \
         FROM null_res_t WHERE k = 2",
    );
    let an_res =
        craton_bolt::exec::agg_with_pre::try_execute_resident(&phys_all_null, &gpu_table, &|_| {
            None
        })
        .unwrap()
        .expect("all-null scalar aggregate must run on resident GPU fast path");
    assert_eq!(
        an_res
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        (n / 4) as i64
    );
    assert_eq!(
        an_res
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        0
    );
    for col_i in 2..=6 {
        assert!(
            an_res.column(col_i).is_null(0),
            "expected SQL NULL for col {col_i}"
        );
    }

    // 3. Bare scalar aggregate (`pre = None`) with nullable Decimal128.
    let bare_res = engine
        .sql("SELECT COUNT(*), COUNT(dec10), SUM(dec10) FROM null_res_t")
        .unwrap()
        .into_record_batch();
    assert_eq!(
        bare_res
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        dec10.iter().filter(|v| v.is_some()).count() as i64
    );

    // 4. Resident fused GROUP BY with nullable WHERE + nullable aggregates + all-NULL group `k = 2` + NaN group `k = 1`.
    let dp_before = metrics().counter(Counter::DevicePipelines).get();
    let gb_res = engine
        .sql(
            "SELECT k, COUNT(*), COUNT(vi64), SUM(vi64), MIN(vf64), AVG(vf64), \
             SUM(dec10), MIN(dec38), MAX(dec38) \
             FROM null_res_t WHERE flag IS NULL OR flag = true GROUP BY k ORDER BY k",
        )
        .unwrap()
        .into_record_batch();
    let dp_after = metrics().counter(Counter::DevicePipelines).get();
    assert!(
        dp_after > dp_before,
        "expected nullable resident GROUP BY to increment DevicePipelines ({dp_before} -> {dp_after})"
    );
    assert_eq!(gb_res.num_rows(), 4);

    // Group k = 1: non-null f64::NAN must stay non-null NaN!
    assert!(!gb_res.column(4).is_null(1));
    assert!(gb_res
        .column(4)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(1)
        .is_nan());

    // Group k = 2: all-NULL values -> COUNT(*) > 0, COUNT(vi64) == 0, all SUM/MIN/MAX/AVG are SQL NULL!
    assert!(
        gb_res
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(2)
            > 0
    );
    assert_eq!(
        gb_res
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(2),
        0
    );
    for col_i in 3..=8 {
        assert!(
            gb_res.column(col_i).is_null(2),
            "expected group k=2 col {col_i} to be SQL NULL"
        );
    }

    // Group k = 0 & 3: exact sum/min/max/avg match against host filter.
    for g in [0usize, 3usize] {
        let g_idxs: Vec<usize> = (0..n)
            .filter(|&i| (keys[i] as usize) == g && (flag[i].is_none() || flag[i] == Some(true)))
            .collect();
        let exp_c64 = g_idxs.iter().filter(|&&i| vi64[i].is_some()).count() as i64;
        let exp_s64: i64 = g_idxs.iter().filter_map(|&i| vi64[i]).sum();
        let exp_sd10: i128 = g_idxs.iter().filter_map(|&i| dec10[i]).sum();
        let exp_mind38: i128 = g_idxs.iter().filter_map(|&i| dec38[i]).min().unwrap();
        let exp_maxd38: i128 = g_idxs.iter().filter_map(|&i| dec38[i]).max().unwrap();
        assert_eq!(
            gb_res
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(g),
            exp_c64
        );
        assert_eq!(
            gb_res
                .column(3)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(g),
            exp_s64
        );
        assert_eq!(
            gb_res
                .column(6)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_sd10
        );
        assert_eq!(
            gb_res
                .column(7)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_mind38
        );
        assert_eq!(
            gb_res
                .column(8)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .value(g),
            exp_maxd38
        );
    }

    // 5. Bare resident GROUP BY (`pre = None`) with nullable Decimal128.
    let dp_bare_before = metrics().counter(Counter::DevicePipelines).get();
    let gb_bare = engine
        .sql("SELECT k, COUNT(dec10), SUM(dec10) FROM null_res_t GROUP BY k ORDER BY k")
        .unwrap()
        .into_record_batch();
    assert!(metrics().counter(Counter::DevicePipelines).get() > dp_bare_before);
    assert!(gb_bare.column(2).is_null(2));
}
