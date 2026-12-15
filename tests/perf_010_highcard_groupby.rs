// SPDX-License-Identifier: AGPL-3.0-only

//! PERF-010 (`q5_customer_ltv`): resident GROUP BY over encoded (narrow / fixed-point)
//! columns must return exactly the host-computed groups. Regression for the VEC4
//! direct GROUP BY kernel dropping the trailing lanes of 4-row groups.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use craton_bolt::Engine;

fn engine_with(schema: Vec<Field>, cols: Vec<ArrayRef>) -> Engine {
    let mut engine = Engine::new().unwrap();
    let batch = RecordBatch::try_new(Arc::new(Schema::new(schema)), cols).unwrap();
    engine.register_table("sales", batch).unwrap();
    engine
}

fn check(n: usize, groups: u32, min_day: i32) {
    // LCG so keys hit the groups in scattered order.
    let mut s = 0x9E37_79B9u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let cust: Vec<i32> = (0..n).map(|_| (next() % groups) as i32).collect();
    let day: Vec<i32> = (0..n).map(|_| (next() % 1825) as i32).collect();
    let qty: Vec<i32> = (0..n).map(|_| (next() % 10) as i32 + 1).collect();
    let price: Vec<f64> = (0..n)
        .map(|_| (next() % 9_500 + 500) as f64 / 100.0)
        .collect();
    let disc: Vec<f64> = (0..n).map(|_| (next() % 30) as f64 / 100.0).collect();

    let mut engine = engine_with(
        vec![
            Field::new("customer_id", DataType::Int32, false),
            Field::new("order_day", DataType::Int32, false),
            Field::new("quantity", DataType::Int32, false),
            Field::new("price", DataType::Float64, false),
            Field::new("discount", DataType::Float64, false),
        ],
        vec![
            Arc::new(Int32Array::from(cust.clone())),
            Arc::new(Int32Array::from(day.clone())),
            Arc::new(Int32Array::from(qty.clone())),
            Arc::new(Float64Array::from(price.clone())),
            Arc::new(Float64Array::from(disc.clone())),
        ],
    );
    let res = engine
        .sql(&format!(
            "SELECT customer_id, SUM(quantity * price - discount) AS lifetime_spend \
             FROM sales WHERE order_day >= {min_day} GROUP BY customer_id"
        ))
        .unwrap()
        .into_record_batch();

    let mut expected: HashMap<i32, f64> = HashMap::new();
    for i in (0..n).filter(|&i| day[i] >= min_day) {
        *expected.entry(cust[i]).or_default() += qty[i] as f64 * price[i] - disc[i];
    }
    assert_eq!(
        res.num_rows(),
        expected.len(),
        "groups={groups} min_day={min_day}"
    );
    let keys = res.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let sums = res
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..keys.len() {
        let e = expected[&keys.value(i)];
        assert!(
            (sums.value(i) - e).abs() <= 1e-6 * e.abs().max(1.0),
            "group {}: got {}, expected {e}",
            keys.value(i),
            sums.value(i)
        );
    }
}

#[test]
#[ignore = "gpu: resident GROUP BY over encoded columns matches host reference"]
fn groupby_over_encoded_columns_matches_host() {
    for (groups, min_day) in [
        (1_000, 730),
        (60_000, 730),
        (100_000, 730),
        (500_000, 0),
        (500_000, 730),
    ] {
        check(2_000_000, groups, min_day);
    }
}

/// Every 4-row group has pattern FFTT (rows 0,1 fail, rows 2,3 pass).
#[test]
#[ignore = "gpu: VEC4 kernels keep rows when the first two lanes of every 4-row group fail the predicate"]
fn vec4_keeps_trailing_lanes_when_leading_lanes_fail() {
    let n = 400_000usize;
    let mut engine = engine_with(
        vec![
            Field::new("lane", DataType::Int32, false),
            Field::new("k", DataType::Int32, false),
            Field::new("v", DataType::Int32, false),
        ],
        vec![
            Arc::new(Int32Array::from(
                (0..n).map(|i| (i % 4) as i32).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(vec![1; n])),
        ],
    );
    let g = engine
        .sql("SELECT k, SUM(v) FROM sales WHERE lane >= 2 GROUP BY k")
        .unwrap()
        .into_record_batch();
    assert_eq!(g.num_rows(), n / 2, "group-by rows");

    let s = engine
        .sql("SELECT SUM(v) FROM sales WHERE lane >= 2")
        .unwrap()
        .into_record_batch();
    let col = s.column(0);
    let total = col
        .as_any()
        .downcast_ref::<Int64Array>()
        .map(|a| a.value(0))
        .or_else(|| {
            col.as_any()
                .downcast_ref::<Int32Array>()
                .map(|a| i64::from(a.value(0)))
        })
        .unwrap();
    assert_eq!(total, (n / 2) as i64, "scalar sum");
}
