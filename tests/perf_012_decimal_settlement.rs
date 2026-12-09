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
