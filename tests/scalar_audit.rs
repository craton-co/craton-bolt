// SPDX-License-Identifier: AGPL-3.0-only

//! PERF-009 (`q4_scalar_audit`): a filtered scalar reduction over a fused
//! Float64 expression must execute on the resident PTX path and stay exact.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use craton_bolt::Engine;

#[test]
#[ignore = "gpu: filtered fused scalar SUM matches host reference"]
fn resident_filtered_scalar_audit_matches_host() {
    let n = 300_000usize;
    // Two-decimal values, as in the sales data, so the fixed-point path is exercised.
    let price: Vec<f64> = (0..n)
        .map(|i| ((i * 37) % 9_999 + 1) as f64 / 100.0)
        .collect();
    let qty: Vec<i32> = (0..n).map(|i| (i % 7) as i32).collect();
    let disc: Vec<f64> = (0..n).map(|i| (i % 30) as f64 / 100.0).collect();
    let tax: Vec<f64> = (0..n).map(|i| (i % 11) as f64 / 100.0).collect();
    let ship: Vec<f64> = (0..n).map(|i| ((i * 13) % 500) as f64 / 100.0).collect();
    let region: Vec<i64> = (0..n).map(|i| (i % 5) as i64).collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("price", DataType::Float64, false),
        Field::new("quantity", DataType::Int32, false),
        Field::new("discount", DataType::Float64, false),
        Field::new("tax", DataType::Float64, false),
        Field::new("shipping_cost", DataType::Float64, false),
        Field::new("region_id", DataType::Int64, false),
    ]));
    let cols: Vec<ArrayRef> = vec![
        Arc::new(Float64Array::from(price.clone())),
        Arc::new(Int32Array::from(qty.clone())),
        Arc::new(Float64Array::from(disc.clone())),
        Arc::new(Float64Array::from(tax.clone())),
        Arc::new(Float64Array::from(ship.clone())),
        Arc::new(Int64Array::from(region.clone())),
    ];
    let mut engine = Engine::new().unwrap();
    engine
        .register_table("sales", RecordBatch::try_new(schema, cols).unwrap())
        .unwrap();

    let res = engine
        .sql(
            "SELECT SUM(price * quantity * (1.0 - discount) + tax - shipping_cost) AS total_audit \
             FROM sales WHERE region_id = 1 AND quantity >= 2",
        )
        .unwrap()
        .into_record_batch();

    let expected: f64 = (0..n)
        .filter(|&i| region[i] == 1 && qty[i] >= 2)
        .map(|i| price[i] * qty[i] as f64 * (1.0 - disc[i]) + tax[i] - ship[i])
        .sum();
    let got = res
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert!(
        (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
        "got {got}, expected {expected}"
    );
}
