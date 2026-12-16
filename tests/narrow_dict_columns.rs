// SPDX-License-Identifier: AGPL-3.0-only
//! Integration tests for `I32Narrow` (`U8`/`U16`) and `F64Dict` (`DictU8`/`DictU16`)
//! resident VRAM column compression across `Engine::sql`, `Engine::execute_sql`,
//! `GROUP BY`, scalar aggregates, filtered/unfiltered projections, and `register_batch`.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, Int32Array, RecordBatch};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use craton_bolt::Engine;

fn build_sales_batch(n_rows: usize, price_mod: usize) -> RecordBatch {
    let region_id: Vec<i32> = (0..n_rows).map(|i| (i % 100) as i32).collect();
    let store_id: Vec<i32> = (0..n_rows).map(|i| (i % 1000) as i32).collect();
    let quantity: Vec<i32> = (0..n_rows).map(|i| ((i % 10) + 1) as i32).collect();
    let price: Vec<f64> = (0..n_rows)
        .map(|i| ((i % price_mod) + 100) as f64 / 100.0)
        .collect();
    let tax: Vec<f64> = (0..n_rows).map(|i| ((i % 200) as f64) / 1000.0).collect();
    let discount: Vec<f64> = (0..n_rows).map(|i| ((i % 150) as f64) / 100.0).collect();

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, false),
        ArrowField::new("store_id", ArrowDataType::Int32, false),
        ArrowField::new("quantity", ArrowDataType::Int32, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
        ArrowField::new("tax", ArrowDataType::Float64, false),
        ArrowField::new("discount", ArrowDataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(region_id)) as ArrayRef,
            Arc::new(Int32Array::from(store_id)) as ArrayRef,
            Arc::new(Int32Array::from(quantity)) as ArrayRef,
            Arc::new(Float64Array::from(price)) as ArrayRef,
            Arc::new(Float64Array::from(tax)) as ArrayRef,
            Arc::new(Float64Array::from(discount)) as ArrayRef,
        ],
    )
    .unwrap()
}

#[test]
#[ignore = "gpu: compressed columns require CUDA"]
fn compressed_columns_q1_groupby_scalar_and_projection() {
    let n_rows = 20_000;
    let batch = build_sales_batch(n_rows, 500);

    let mut engine = Engine::new().expect("Engine::new");
    engine
        .register_table("sales", batch.clone())
        .expect("register");

    // 1. Q1 (`bolt_sales_bench/q1_article_region_net`) via both `sql` and `execute_sql`.
    let q1_sql = "SELECT region_id, SUM((price * (1.0 + tax)) - discount) AS net_total \
                  FROM sales WHERE region_id < 50 GROUP BY region_id ORDER BY region_id";
    let r1 = engine.sql(q1_sql).expect("q1 sql").into_record_batch();
    let r1_exec = engine
        .execute_sql(q1_sql)
        .expect("q1 execute_sql")
        .into_record_batch();
    assert_eq!(r1.num_rows(), 50);
    assert_eq!(r1_exec.num_rows(), 50);

    let r1_regions = r1.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let r1_nets = r1
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let r1e_nets = r1_exec
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();

    let mut expected = vec![0.0_f64; 50];
    for i in 0..n_rows {
        let reg = i % 100;
        if reg < 50 {
            let p = ((i % 500) + 100) as f64 / 100.0;
            let t = ((i % 200) as f64) / 1000.0;
            let d = ((i % 150) as f64) / 100.0;
            expected[reg] += (p * (1.0 + t)) - d;
        }
    }
    for (reg, &exp) in expected.iter().enumerate() {
        assert_eq!(r1_regions.value(reg), reg as i32);
        assert!(
            (r1_nets.value(reg) - exp).abs() < 1e-6,
            "reg {reg}: got {}, expected {exp}",
            r1_nets.value(reg),
        );
        assert!((r1e_nets.value(reg) - exp).abs() < 1e-6);
    }

    // 2. Scalar aggregate (`U8` + `DictU8` + `DictU16`).
    let q_scalar =
        "SELECT SUM((price * (1.0 + tax)) - discount) AS total FROM sales WHERE region_id < 50";
    let rs = engine
        .sql(q_scalar)
        .expect("scalar sql")
        .into_record_batch();
    let rs_val = rs
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    let expected_sum: f64 = expected.iter().sum();
    assert!((rs_val - expected_sum).abs() < 1e-5);

    // 3. `U16` (`store_id` 0..999) + `DictU16` (`price`) + `U8` (`quantity`) `GROUP BY`.
    let q_store = "SELECT store_id, SUM(price * quantity * (1.0 - discount)) AS rev \
                   FROM sales WHERE store_id < 10 GROUP BY store_id ORDER BY store_id";
    let rst = engine.sql(q_store).expect("store groupby");
    assert_eq!(rst.num_rows(), 10);

    // 4. Filtered projection over `I32Narrow` + `F64Dict`.
    let q_proj = "SELECT region_id, store_id, price, tax, discount FROM sales WHERE region_id = 7";
    let rp = engine
        .sql(q_proj)
        .expect("filtered projection")
        .into_record_batch();
    assert_eq!(rp.num_rows(), n_rows / 100);
    let rp_reg = rp.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let rp_price = rp
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for row in 0..rp.num_rows() {
        assert_eq!(rp_reg.value(row), 7);
        let orig_i = row * 100 + 7;
        let exp_p = ((orig_i % 500) + 100) as f64 / 100.0;
        assert_eq!(rp_price.value(row).to_bits(), exp_p.to_bits());
    }
}

#[test]
#[ignore = "gpu: compressed columns require CUDA"]
fn compressed_columns_fallback_and_incremental_append() {
    // 70_000 distinct prices -> exceeds MAX_DICT=65_536 -> raw `F64` fallback.
    let batch1 = build_sales_batch(70_000, 70_000);
    let batch2 = build_sales_batch(5_000, 100);

    let mut engine = Engine::new().expect("Engine::new");
    engine.register_table("sales", batch1).expect("register");
    let r1 = engine
        .sql("SELECT SUM(price) FROM sales WHERE region_id = 0")
        .expect("before append")
        .into_record_batch();
    let v1 = r1
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert!(v1 > 0.0);

    // Append batch2 -> incremental_rebuild must cleanly re-upload `I32Narrow`/`F64`.
    engine
        .register_batch("sales", batch2)
        .expect("register_batch");
    let r2 = engine
        .sql("SELECT COUNT(*) FROM sales WHERE region_id = 0")
        .expect("after append")
        .into_record_batch();
    let cnt = r2
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(cnt, 750);

    // 300_000 rows exercises the `std::thread::scope` parallel `try_dict_encode_f64`
    // path (>= 262_144 rows), including late unseen values in the tail.
    let mut big_prices: Vec<f64> = (0..300_000)
        .map(|i| ((i % 300) + 1) as f64 * 0.25)
        .collect();
    big_prices[280_000] = 9999.125; // unseen in the first 65_536 sample -> sequential fallback
    let big_region: Vec<i32> = (0..300_000).map(|i| i % 60).collect();
    let big_schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("region_id", ArrowDataType::Int32, false),
        ArrowField::new("price", ArrowDataType::Float64, false),
    ]));
    let big_batch = RecordBatch::try_new(
        big_schema,
        vec![
            Arc::new(Int32Array::from(big_region)) as ArrayRef,
            Arc::new(Float64Array::from(big_prices.clone())) as ArrayRef,
        ],
    )
    .unwrap();
    engine
        .register_table("big_sales", big_batch)
        .expect("register big_sales");
    let rb = engine
        .sql("SELECT SUM(price) FROM big_sales WHERE region_id < 50")
        .expect("big_sales sum")
        .into_record_batch();
    let got_sum = rb
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    let exp_sum: f64 = big_prices
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 60 < 50)
        .map(|(_, &p)| p)
        .sum();
    assert!((got_sum - exp_sum).abs() < 1e-4);
}
