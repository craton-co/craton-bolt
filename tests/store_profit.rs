// SPDX-License-Identifier: AGPL-3.0-only
//! Regression tests for PERF-008 (`q3_store_profit`, `F64Fixed` narrow fixed-point
//! columns, `Int32`/`Int64` fixed-point rewrites including `WHERE` predicates,
//! split 32-bit `atom.shared.add.u32`, and 4x vectorized `VEC4_LOOP` + tail).

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use craton_bolt::Engine;

fn build_sales_batch(n_rows: usize) -> RecordBatch {
    let store_id: Vec<i32> = (0..n_rows).map(|i| (i % 1000) as i32).collect();
    let quantity: Vec<i32> = (0..n_rows)
        .map(|i| (((i / 1000 + i) % 10) + 1) as i32)
        .collect();
    // 19,501 distinct prices (5.00..200.00) -> F64Fixed u16 (scale=100)
    let price: Vec<f64> = (0..n_rows)
        .map(|i| ((i % 19_501) + 500) as f64 / 100.0)
        .collect();
    // 201 distinct taxes (0.050..0.250) -> F64Fixed u8 (scale=1000)
    let tax: Vec<f64> = (0..n_rows)
        .map(|i| ((i % 201) + 50) as f64 / 1000.0)
        .collect();
    // 1,501 distinct discounts (0.00..15.00) -> F64Fixed u16 (scale=100)
    let discount: Vec<f64> = (0..n_rows).map(|i| (i % 1501) as f64 / 100.0).collect();
    // 2,301 distinct shipping costs (2.00..25.00) -> F64Fixed u16 (scale=100)
    let shipping_cost: Vec<f64> = (0..n_rows)
        .map(|i| ((i % 2301) + 200) as f64 / 100.0)
        .collect();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("store_id", ArrowDataType::Int32, false),
        ArrowField::new("quantity", ArrowDataType::Int32, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
        ArrowField::new("tax", ArrowDataType::Float64, false),
        ArrowField::new("discount", ArrowDataType::Float64, false),
        ArrowField::new("shipping_cost", ArrowDataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(store_id)) as ArrayRef,
            Arc::new(Int32Array::from(quantity)) as ArrayRef,
            Arc::new(Float64Array::from(price)) as ArrayRef,
            Arc::new(Float64Array::from(tax)) as ArrayRef,
            Arc::new(Float64Array::from(discount)) as ArrayRef,
            Arc::new(Float64Array::from(shipping_cost)) as ArrayRef,
        ],
    )
    .unwrap()
}

#[test]
#[ignore = "gpu: store profit kernel requires CUDA"]
fn q3_store_profit_sql_and_execute_sql_match_cpu_with_tail() {
    // Non-multiple of 4 (20_003) exercises both `VEC4_LOOP` and `ROW_LOOP` tail.
    let n_rows = 20_003;
    let batch = build_sales_batch(n_rows);
    let mut engine = Engine::new().expect("Engine::new");
    engine.register_table("sales", batch).expect("register");

    let q3_bench = "SELECT store_id, \
                    SUM((quantity * price * (1.0 + tax)) - discount - shipping_cost) AS net_profit, \
                    SUM(quantity) AS total_units \
                    FROM sales WHERE quantity >= 2 AND price > 20.0 \
                    GROUP BY store_id ORDER BY store_id";

    let mut exp_profit = vec![0.0_f64; 1000];
    let mut exp_units = vec![0_i64; 1000];
    for i in 0..n_rows {
        let s = i % 1000;
        let q = (((i / 1000 + i) % 10) + 1) as i64;
        let p = ((i % 19_501) + 500) as f64 / 100.0;
        if q >= 2 && p > 20.0 {
            let t = ((i % 201) + 50) as f64 / 1000.0;
            let d = (i % 1501) as f64 / 100.0;
            let sc = ((i % 2301) + 200) as f64 / 100.0;
            exp_profit[s] += ((q as f64) * p * (1.0 + t)) - d - sc;
            exp_units[s] += q;
        }
    }

    let r_sql = engine.sql(q3_bench).expect("q3 sql").into_record_batch();
    let r_exec = engine
        .execute_sql(q3_bench)
        .expect("q3 execute_sql")
        .into_record_batch();
    assert_eq!(r_sql.num_rows(), 1000);
    assert_eq!(r_exec.num_rows(), 1000);

    let stores = r_sql
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let profits = r_sql
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let units = r_sql
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let exec_profits = r_exec
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let exec_units = r_exec
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();

    for s in 0..1000 {
        assert_eq!(stores.value(s), s as i32);
        assert_eq!(units.value(s), exp_units[s]);
        assert_eq!(exec_units.value(s), exp_units[s]);
        assert!(
            (profits.value(s) - exp_profit[s]).abs() < 1e-6,
            "store {s}: got {}, expected {}",
            profits.value(s),
            exp_profit[s]
        );
        assert!((exec_profits.value(s) - exp_profit[s]).abs() < 1e-6);
    }

    // Also verify the exact query from PERF-008 doc.
    let q3_doc =
        "SELECT store_id, SUM(price * quantity * (1.0 - discount) - shipping_cost) AS profit \
                  FROM sales GROUP BY store_id ORDER BY store_id";
    let r_doc = engine
        .execute_sql(q3_doc)
        .expect("q3 doc")
        .into_record_batch();
    assert_eq!(r_doc.num_rows(), 1000);
    let doc_profits = r_doc
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for s in 0..10 {
        let mut exp = 0.0_f64;
        for i in (s..n_rows).step_by(1000) {
            let q = (((i / 1000 + i) % 10) + 1) as f64;
            let p = ((i % 19_501) + 500) as f64 / 100.0;
            let d = (i % 1501) as f64 / 100.0;
            let sc = ((i % 2301) + 200) as f64 / 100.0;
            exp += p * q * (1.0 - d) - sc;
        }
        assert!(
            (doc_profits.value(s) - exp).abs() < 1e-6,
            "doc store {s}: got {}, expected {}",
            doc_profits.value(s),
            exp
        );
    }

    // Filtered projection over F64Fixed u8 & u16 must be bit-exact.
    let proj = engine
        .sql("SELECT store_id, price, tax FROM sales WHERE store_id = 7")
        .expect("proj")
        .into_record_batch();
    let p_price = proj
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let p_tax = proj
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for row in 0..proj.num_rows() {
        let orig = row * 1000 + 7;
        let exp_p = ((orig % 19_501) + 500) as f64 / 100.0;
        let exp_t = ((orig % 201) + 50) as f64 / 1000.0;
        assert_eq!(p_price.value(row).to_bits(), exp_p.to_bits());
        assert_eq!(p_tax.value(row).to_bits(), exp_t.to_bits());
    }
}
