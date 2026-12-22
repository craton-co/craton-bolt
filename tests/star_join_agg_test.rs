// SPDX-License-Identifier: Apache-2.0
//! End-to-end GPU tests for the fused star-schema join + aggregate executor.

#![cfg(not(feature = "cuda-stub"))]

use std::sync::Arc;

use arrow_array::{Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use craton_bolt::Engine;

fn make_star_engine(fact_rows: usize, dup_dim_key: bool) -> Engine {
    let mut engine = Engine::new().expect("engine");
    let d_keys: Vec<i32> = if dup_dim_key {
        vec![1, 1, 2, 3, 4]
    } else {
        (1..=10).collect()
    };
    let d_years: Vec<i32> = d_keys.iter().map(|k| 1990 + (k % 3)).collect();
    let d_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("d_datekey", ArrowDataType::Int32, false),
            ArrowField::new("d_year", ArrowDataType::Int32, false),
        ])),
        vec![
            Arc::new(Int32Array::from(d_keys)),
            Arc::new(Int32Array::from(d_years)),
        ],
    )
    .unwrap();

    let p_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("p_partkey", ArrowDataType::Int32, false),
            ArrowField::new("p_brand", ArrowDataType::Utf8, false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec!["B1", "B2", "B1", "B3", "B2"])),
        ],
    )
    .unwrap();

    let lo_date: Vec<i32> = (0..fact_rows).map(|i| ((i % 10) + 1) as i32).collect();
    let lo_part: Vec<i32> = (0..fact_rows).map(|i| ((i % 5) + 1) as i32).collect();
    let lo_disc: Vec<i32> = (0..fact_rows).map(|i| (i % 5) as i32).collect();
    let lo_rev: Vec<i64> = (0..fact_rows).map(|i| ((i % 100) + 10) as i64).collect();
    let lo_cost: Vec<i64> = (0..fact_rows).map(|i| ((i % 10) + 1) as i64).collect();
    let f_batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("lo_orderdate", ArrowDataType::Int32, false),
            ArrowField::new("lo_partkey", ArrowDataType::Int32, false),
            ArrowField::new("lo_discount", ArrowDataType::Int32, false),
            ArrowField::new("lo_revenue", ArrowDataType::Int64, false),
            ArrowField::new("lo_supplycost", ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(lo_date)),
            Arc::new(Int32Array::from(lo_part)),
            Arc::new(Int32Array::from(lo_disc)),
            Arc::new(Int64Array::from(lo_rev)),
            Arc::new(Int64Array::from(lo_cost)),
        ],
    )
    .unwrap();

    engine.register_table("ddate", d_batch).unwrap();
    engine.register_table("part", p_batch).unwrap();
    engine.register_table("lineorder", f_batch).unwrap();
    engine
}

#[test]
#[ignore = "gpu:star_join"]
fn star_join_scalar_and_grouped_match_fallback() {
    let engine = make_star_engine(12_000, false);
    let sqls = [
        "SELECT SUM(lo_revenue * lo_discount) AS rev \
         FROM lineorder JOIN ddate ON lo_orderdate = d_datekey \
         WHERE d_year = 1991 AND lo_discount >= 1 AND lo_discount <= 3",
        "SELECT d_year, p_brand, SUM(lo_revenue - lo_supplycost) AS profit \
         FROM lineorder JOIN ddate ON lo_orderdate = d_datekey \
         JOIN part ON lo_partkey = p_partkey \
         WHERE p_brand = 'B1' OR p_brand = 'B2' \
         GROUP BY d_year, p_brand ORDER BY d_year, p_brand",
        "SELECT SUM(lo_revenue) AS rev \
         FROM lineorder JOIN ddate ON lo_orderdate = d_datekey \
         WHERE d_year = 9999",
        "SELECT d_year, SUM(lo_revenue) AS rev \
         FROM lineorder JOIN ddate ON lo_orderdate = d_datekey \
         WHERE d_year = 9999 GROUP BY d_year",
    ];
    for sql in sqls {
        std::env::remove_var("BOLT_STAR_JOIN");
        let fast = engine.sql(sql).unwrap().into_record_batch();
        std::env::set_var("BOLT_STAR_JOIN", "0");
        let slow = engine.sql(sql).unwrap().into_record_batch();
        std::env::remove_var("BOLT_STAR_JOIN");
        assert_eq!(
            fast.num_rows(),
            slow.num_rows(),
            "row count mismatch on {sql}"
        );
        assert_eq!(
            fast.num_columns(),
            slow.num_columns(),
            "col count mismatch on {sql}"
        );
        for c in 0..fast.num_columns() {
            assert_eq!(
                fast.column(c).as_ref(),
                slow.column(c).as_ref(),
                "col {c} mismatch on {sql}"
            );
        }
    }
}

#[test]
#[ignore = "gpu:star_join"]
fn star_join_non_unique_dim_falls_back_cleanly() {
    let engine = make_star_engine(12_000, true);
    let sql = "SELECT SUM(lo_revenue) AS rev FROM lineorder JOIN ddate ON lo_orderdate = d_datekey WHERE d_year = 1991";
    let fast = engine.sql(sql).unwrap().into_record_batch();
    assert_eq!(fast.num_rows(), 1);
    let val = fast
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert!(val > 0);
}
