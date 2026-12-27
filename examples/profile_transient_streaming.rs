// SPDX-License-Identifier: AGPL-3.0-only
//! Profile 10M-row streaming execution (1x10M and 8x1.25M) on a 14-column
//! Sales-like schema, comparing:
//!   1. Baseline: replace_table -> sql -> deregister_table
//!   2. Single-thread transient: Engine::sql_on_batch (cached plan + projected + pinned async + stream overlap)
//!   3. Parallel Database transient: upload_batch_async outside db.with_engine + execute_transient_staged

use std::sync::Arc;
use std::time::Instant;

use arrow_array::{Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use craton_bolt::{Database, Engine};

const SQL: &str = "SELECT region_id, SUM((price * (1.0 + tax)) - discount) AS net_total \
                   FROM __input_0 WHERE region_id < 50 GROUP BY region_id ORDER BY region_id";

fn make_sales_14col_batch(rows: usize, offset: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int64, false),
        Field::new("region_id", DataType::Int32, false),
        Field::new("category_id", DataType::Int32, false),
        Field::new("store_id", DataType::Int32, false),
        Field::new("customer_id", DataType::Int64, false),
        Field::new("order_day", DataType::Int32, false),
        Field::new("quantity", DataType::Int32, false),
        Field::new("price", DataType::Float64, false),
        Field::new("tax", DataType::Float64, false),
        Field::new("discount", DataType::Float64, false),
        Field::new("shipping_cost", DataType::Float64, false),
        Field::new("store_lat", DataType::Float64, false),
        Field::new("store_lon", DataType::Float64, false),
        Field::new("unit_margin", DataType::Float64, false),
    ]));

    let i64_a: Vec<i64> = (0..rows).map(|i| (i + offset) as i64).collect();
    let region: Vec<i32> = (0..rows).map(|i| ((i + offset) % 100) as i32).collect();
    let i32_a: Vec<i32> = (0..rows).map(|i| (i % 50) as i32).collect();
    let price: Vec<f64> = (0..rows).map(|i| 10.0 + (i % 90) as f64).collect();
    let tax: Vec<f64> = vec![0.08; rows];
    let discount: Vec<f64> = vec![1.25; rows];
    let f64_unused: Vec<f64> = vec![3.5; rows];

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(i64_a.clone())),
            Arc::new(Int32Array::from(region)),
            Arc::new(Int32Array::from(i32_a.clone())),
            Arc::new(Int32Array::from(i32_a.clone())),
            Arc::new(Int64Array::from(i64_a)),
            Arc::new(Int32Array::from(i32_a.clone())),
            Arc::new(Int32Array::from(i32_a)),
            Arc::new(Float64Array::from(price)),
            Arc::new(Float64Array::from(tax)),
            Arc::new(Float64Array::from(discount)),
            Arc::new(Float64Array::from(f64_unused.clone())),
            Arc::new(Float64Array::from(f64_unused.clone())),
            Arc::new(Float64Array::from(f64_unused.clone())),
            Arc::new(Float64Array::from(f64_unused)),
        ],
    )
    .unwrap()
}

fn main() {
    println!("Generating 10M-row (1x10M) and 8x1.25M 14-column Sales batches...");
    let b10m = make_sales_14col_batch(10_000_000, 0);
    let b1_25m: Vec<RecordBatch> = (0..8)
        .map(|k| make_sales_14col_batch(1_250_000, k * 1_250_000))
        .collect();

    {
        let mut engine = Engine::new().expect("Engine::new");
        // Warm up PTX JIT + pools
        let warm = make_sales_14col_batch(8_192, 0);
        let _ = engine.sql_on_batch("__input_0", warm.clone(), SQL).unwrap();
        engine.replace_table("__input_0", warm).unwrap();
        let _ = engine.sql(SQL).unwrap();
        engine.deregister_table("__input_0").unwrap();

        // 1. Baseline 1x10M
        let t0 = Instant::now();
        engine.replace_table("__input_0", b10m.clone()).unwrap();
        let t_rep = t0.elapsed();
        let t1 = Instant::now();
        let res = engine.sql(SQL).unwrap().into_record_batch();
        let t_sql = t1.elapsed();
        let t2 = Instant::now();
        engine.deregister_table("__input_0").unwrap();
        let t_deg = t2.elapsed();
        assert_eq!(res.num_rows(), 50);
        println!(
            "[1x10M baseline]   replace={:.2} ms  sql={:.2} ms  deregister={:.2} ms  TOTAL={:.2} ms",
            t_rep.as_secs_f64() * 1000.0,
            t_sql.as_secs_f64() * 1000.0,
            t_deg.as_secs_f64() * 1000.0,
            (t_rep + t_sql + t_deg).as_secs_f64() * 1000.0,
        );

        // 2. Transient 1x10M
        let t0 = Instant::now();
        let res = engine
            .sql_on_batch("__input_0", b10m.clone(), SQL)
            .unwrap()
            .into_record_batch();
        let t_tr = t0.elapsed();
        assert_eq!(res.num_rows(), 50);
        println!(
            "[1x10M sql_on_batch] TOTAL={:.2} ms",
            t_tr.as_secs_f64() * 1000.0,
        );

        // 3. Baseline 8x1.25M
        let mut rep_ms = 0.0;
        let mut sql_ms = 0.0;
        let mut deg_ms = 0.0;
        for b in &b1_25m {
            let t0 = Instant::now();
            engine.replace_table("__input_0", b.clone()).unwrap();
            rep_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let res = engine.sql(SQL).unwrap().into_record_batch();
            sql_ms += t1.elapsed().as_secs_f64() * 1000.0;
            let t2 = Instant::now();
            engine.deregister_table("__input_0").unwrap();
            deg_ms += t2.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(res.num_rows(), 50);
        }
        println!(
            "[8x1.25M baseline] replace={rep_ms:.2} ms  sql={sql_ms:.2} ms  deregister={deg_ms:.2} ms  TOTAL={:.2} ms",
            rep_ms + sql_ms + deg_ms
        );

        // 4. Transient 8x1.25M (single-thread)
        let t0 = Instant::now();
        for b in &b1_25m {
            let res = engine
                .sql_on_batch("__input_0", b.clone(), SQL)
                .unwrap()
                .into_record_batch();
            assert_eq!(res.num_rows(), 50);
        }
        println!(
            "[8x1.25M sql_on_batch] TOTAL={:.2} ms",
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }

    // 5. Parallel Database transient 8x1.25M across 4 worker threads
    {
        let db = Database::open(Engine::builder()).expect("Database::open");
        let plan = db
            .prepare_transient_sql("__input_0", b1_25m[0].schema(), SQL)
            .expect("prepare_transient_sql");
        // Warm up PTX JIT on Database
        let warm = make_sales_14col_batch(8_192, 0);
        let staged = plan.upload_batch_async(&warm).unwrap();
        let _ = db
            .execute_transient_staged(plan.clone(), warm, staged)
            .unwrap();

        let t0 = Instant::now();
        std::thread::scope(|s| {
            for chunk in b1_25m.chunks(2) {
                let db_c = db.clone();
                let plan_c = plan.clone();
                s.spawn(move || {
                    for b in chunk {
                        let staged = plan_c.upload_batch_async(b).unwrap();
                        let res = db_c
                            .execute_transient_staged(plan_c.clone(), b.clone(), staged)
                            .unwrap()
                            .into_record_batch();
                        assert_eq!(res.num_rows(), 50);
                    }
                });
            }
        });
        println!(
            "[8x1.25M parallel 4T] TOTAL={:.2} ms",
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        db.close();
    }
}
