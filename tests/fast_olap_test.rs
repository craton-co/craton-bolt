// SPDX-License-Identifier: Apache-2.0
//! Parity tests for `exec::fast_olap` verifying bit-for-bit identical results
//! between `BOLT_FAST_OLAP=1` (default) and `BOLT_FAST_OLAP=0` (general path).

use std::sync::Arc;

use arrow_array::{Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use craton_bolt::Engine;

fn make_wide_hits_batch(n: usize) -> RecordBatch {
    let watch_id: Vec<i64> = (0..n as i64).map(|i| 10_000 + (i % 40_000)).collect();
    let user_id: Vec<i64> = (0..n as i64).map(|i| 100 + (i % 5_000)).collect();
    let region_id: Vec<i32> = (0..n as i32).map(|i| i % 37).collect();
    let client_ip: Vec<i32> = (0..n as i32).map(|i| 1_000 + (i % 200)).collect();
    let adv_id: Vec<i32> = (0..n as i32).map(|i| i % 11).collect();
    let res_w: Vec<i32> = (0..n as i32).map(|i| 800 + (i % 5) * 200).collect();
    let is_ref: Vec<i32> = (0..n as i32).map(|i| i % 2).collect();
    let event_time: Vec<i64> = (0..n as i64).map(|i| 1_372_000_000 + ((i * 7919) % 100_000)).collect();
    let phrases: Vec<String> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                String::new()
            } else {
                format!("phrase_{}", i % 120)
            }
        })
        .collect();
    let urls: Vec<String> = (0..n)
        .map(|i| {
            if i % 17 == 0 {
                format!("https://example.com/google/page_{}", i % 50)
            } else {
                format!("https://other.org/item_{}", i % 300)
            }
        })
        .collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("watchid", DataType::Int64, false),
        Field::new("userid", DataType::Int64, false),
        Field::new("regionid", DataType::Int32, false),
        Field::new("clientip", DataType::Int32, false),
        Field::new("advengineid", DataType::Int32, false),
        Field::new("resolutionwidth", DataType::Int32, false),
        Field::new("isrefresh", DataType::Int32, false),
        Field::new("eventtime", DataType::Int64, false),
        Field::new("searchphrase", DataType::Utf8, false),
        Field::new("url", DataType::Utf8, false),
    ]));

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(watch_id)),
            Arc::new(Int64Array::from(user_id)),
            Arc::new(Int32Array::from(region_id)),
            Arc::new(Int32Array::from(client_ip)),
            Arc::new(Int32Array::from(adv_id)),
            Arc::new(Int32Array::from(res_w)),
            Arc::new(Int32Array::from(is_ref)),
            Arc::new(Int64Array::from(event_time)),
            Arc::new(StringArray::from(phrases)),
            Arc::new(StringArray::from(urls)),
        ],
    )
    .expect("build wide hits batch")
}

fn batch_to_rows(b: &RecordBatch) -> Vec<Vec<String>> {
    let mut rows = Vec::with_capacity(b.num_rows());
    for r in 0..b.num_rows() {
        let mut row = Vec::with_capacity(b.num_columns());
        for c in 0..b.num_columns() {
            let col = b.column(c);
            let s = if col.is_null(r) {
                "NULL".to_string()
            } else {
                arrow::util::display::array_value_to_string(col.as_ref(), r).unwrap()
            };
            row.push(s);
        }
        rows.push(row);
    }
    rows
}

#[test]
#[ignore = "gpu: requires CUDA"]
fn fast_olap_matches_general_engine_parity() {
    let batch = make_wide_hits_batch(60_000);
    let mut engine = Engine::new().expect("engine init");
    engine
        .register_table("hits", batch)
        .expect("register hits");

    let queries = [
        // 1. Scalar COUNT(DISTINCT) — Int64 and Utf8 (DictRegistry)
        "SELECT COUNT(DISTINCT userid) FROM hits",
        "SELECT COUNT(DISTINCT searchphrase) FROM hits",
        // 2. Grouped COUNT(DISTINCT)
        "SELECT regionid, COUNT(DISTINCT userid) AS u FROM hits GROUP BY regionid ORDER BY u DESC, regionid ASC LIMIT 10",
        "SELECT searchphrase, COUNT(DISTINCT userid) AS u FROM hits WHERE searchphrase <> '' GROUP BY searchphrase ORDER BY u DESC, searchphrase ASC LIMIT 10",
        // 3. MultiAggGroupBy (Q9 shape)
        "SELECT regionid, SUM(advengineid), COUNT(*) AS c, AVG(resolutionwidth), COUNT(DISTINCT userid) FROM hits GROUP BY regionid ORDER BY c DESC, regionid ASC LIMIT 10",
        // 4. Direct Top-K with Filter and StringLikeFilter (Q23–Q26 shapes)
        "SELECT watchid, eventtime, url FROM hits WHERE url LIKE '%google%' ORDER BY eventtime ASC, watchid ASC LIMIT 10",
        "SELECT searchphrase FROM hits WHERE searchphrase <> '' ORDER BY eventtime ASC LIMIT 10",
        // 5. Column-pruned GROUP BY + COUNT(*) / AVG(LENGTH) (Q12, Q14, Q27, Q33 shapes)
        "SELECT searchphrase, COUNT(*) AS c FROM hits WHERE searchphrase <> '' GROUP BY searchphrase ORDER BY c DESC, searchphrase ASC LIMIT 10",
        "SELECT url, COUNT(*) AS c FROM hits GROUP BY url ORDER BY c DESC, url ASC LIMIT 10",
        "SELECT regionid, AVG(LENGTH(url)) AS l, COUNT(*) AS c FROM hits GROUP BY regionid ORDER BY c DESC, regionid ASC LIMIT 10",
    ];

    for sql in queries {
        std::env::set_var("BOLT_FAST_OLAP", "1");
        let fast = engine
            .sql(sql)
            .unwrap_or_else(|e| panic!("fast failed on {sql}: {e}"))
            .into_record_batch();

        std::env::set_var("BOLT_FAST_OLAP", "0");
        let slow = engine
            .sql(sql)
            .unwrap_or_else(|e| panic!("slow failed on {sql}: {e}"))
            .into_record_batch();

        std::env::remove_var("BOLT_FAST_OLAP");

        assert_eq!(
            batch_to_rows(&fast),
            batch_to_rows(&slow),
            "parity mismatch for SQL: {sql}"
        );
    }
}
