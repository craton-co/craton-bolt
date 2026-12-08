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
