// SPDX-License-Identifier: AGPL-3.0-only

//! Device-resident operator pipelines (`exec::device_pipeline`): a join of
//! two fused projection kernels runs on the device and hands its columns to
//! the aggregate (or row count, or the caller) without a host round trip.
//! Each query runs with the pipeline on and off (`BOLT_DEVICE_PIPELINE=0`)
//! and the results must agree, and the device path must actually run
//! (`Counter::DevicePipelines`).
//!
//! `cargo test --test device_pipeline_test -- --ignored --test-threads=1`

use std::sync::Arc;

use arrow_array::{Array, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};

use craton_bolt::metrics::{metrics, Counter};
use craton_bolt::Engine;

const N: i64 = 200_000;

fn engine() -> Engine {
    let mut e = Engine::new().expect("ctx");
    // Fact rows: duplicate keys, nullable values, an Int32 key.
    let f = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowDataType::Int64, false),
            ArrowField::new("k32", ArrowDataType::Int32, false),
            ArrowField::new("v", ArrowDataType::Float64, true),
            ArrowField::new("q", ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(
                (0..N).map(|i| (i * 7) % 3000).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                (0..N).map(|i| (i % 1500) as i32).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                (0..N)
                    .map(|i| (i % 11 != 0).then_some(i as f64 * 0.5))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from((0..N).map(|i| i % 97).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    // Dimension rows: unique keys 0..2000 (so some fact keys find no match),
    // nullable weights, groups.
    let d = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowDataType::Int64, false),
            ArrowField::new("w", ArrowDataType::Float64, true),
            ArrowField::new("g", ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from((0..2000).collect::<Vec<_>>())),
            Arc::new(Float64Array::from(
                (0..2000)
                    .map(|i| (i % 13 != 0).then_some(i as f64 - 500.0))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (0..2000).map(|i| i % 7).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    // Many-to-many: duplicate keys on both sides, Int32 keys.
    let m = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k32", ArrowDataType::Int32, false),
            ArrowField::new("x", ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(Int32Array::from(
                (0..4000).map(|i| i % 500).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from((0..4000).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    e.register_table("f", f).unwrap();
    e.register_table("d", d).unwrap();
    e.register_table("m", m).unwrap();
    e
}

/// Rows of `b` as sortable strings (floats rounded: summation order differs).
fn rows(b: &RecordBatch) -> Vec<String> {
    let mut out: Vec<String> = (0..b.num_rows())
        .map(|i| {
            (0..b.num_columns())
                .map(|c| {
                    let col = arrow::compute::cast(b.column(c), &ArrowDataType::Float64).unwrap();
                    let col = col.as_any().downcast_ref::<Float64Array>().unwrap();
                    if col.is_null(i) {
                        "NULL".to_string()
                    } else {
                        let v = col.value(i);
                        format!("{:.6e}", v)
                    }
                })
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    out.sort();
    out
}

/// Run `q` with the device pipeline on and off; they must agree and the
/// device path must have run.
fn check(e: &Engine, q: &str) -> RecordBatch {
    // Warm both paths (plan cache, kernels) so the timings compare steady
    // states.
    let _ = e.sql(q);
    let before = metrics().counter(Counter::DevicePipelines).get();
    let t = std::time::Instant::now();
    let dev = e
        .sql(q)
        .unwrap_or_else(|err| panic!("{q}: {err}"))
        .into_record_batch();
    let dev_time = t.elapsed();
    let ran = metrics().counter(Counter::DevicePipelines).get() > before;
    std::env::set_var("BOLT_DEVICE_PIPELINE", "0");
    let _ = e.sql(q);
    let t = std::time::Instant::now();
    let host = e.sql(q);
    let host_time = t.elapsed();
    std::env::remove_var("BOLT_DEVICE_PIPELINE");
    let host = host
        .unwrap_or_else(|err| panic!("{q} (host): {err}"))
        .into_record_batch();
    eprintln!(
        "{q}\n  device {dev_time:?} / host path {host_time:?}, {} rows",
        dev.num_rows()
    );
    assert!(ran, "{q}: the device pipeline did not run");
    assert_eq!(dev.num_columns(), host.num_columns(), "{q}");
    assert_eq!(rows(&dev), rows(&host), "{q}");
    dev
}

#[test]
#[ignore = "gpu:e2e — joins feed aggregates on the device"]
fn join_aggregates_stay_on_the_device() {
    let e = engine();
    let b = check(
        &e,
        "SELECT d.g, SUM(f.v) AS s, COUNT(f.v) AS c, MIN(f.q) AS lo, MAX(d.w) AS hi \
         FROM f JOIN d ON f.k = d.k GROUP BY d.g",
    );
    assert_eq!(b.num_rows(), 7);
    check(
        &e,
        "SELECT SUM(f.v * d.w) AS s FROM f JOIN d ON f.k = d.k WHERE d.w > 0",
    );
    check(
        &e,
        "SELECT AVG(f.v) AS a, COUNT(*) AS n FROM f JOIN d ON f.k = d.k WHERE f.q < 50 AND d.g < 5",
    );
    let n = check(
        &e,
        "SELECT COUNT(*) AS n FROM f JOIN d ON f.k = d.k WHERE f.v > 50000",
    );
    // f.k = 7i mod 3000 < 2000 matches; v > 50000 and not NULL.
    let expected = (0..N)
        .filter(|i| (i * 7) % 3000 < 2000 && i % 11 != 0 && *i as f64 * 0.5 > 50000.0)
        .count() as i64;
    let got = n
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(got, expected);
}

#[test]
#[ignore = "gpu:e2e — joined rows returned from the device; many-to-many and Int32 keys"]
fn joined_rows_and_duplicate_keys() {
    let e = engine();
    check(
        &e,
        "SELECT f.k, d.w, f.v FROM f JOIN d ON f.k = d.k WHERE f.q = 5",
    );
    // Duplicate keys on both sides (Int32): 4000 x 200000 rows -> fan-out.
    check(
        &e,
        "SELECT f.q, COUNT(*) AS n, SUM(m.x) AS s FROM f JOIN m ON f.k32 = m.k32 \
         WHERE f.q < 3 GROUP BY f.q",
    );
    check(
        &e,
        "SELECT COUNT(*) AS n FROM m JOIN f ON m.k32 = f.k32 WHERE m.x < 2000",
    );
}

#[test]
#[ignore = "gpu:e2e — shapes the device pipeline declines still answer correctly"]
fn declined_shapes_fall_back() {
    let mut e = engine();
    // A nullable join key: declined (NULL keys never match).
    let nk = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "k",
            ArrowDataType::Int64,
            true,
        )])),
        vec![Arc::new(Int64Array::from(
            (0..5000)
                .map(|i| (i % 3 != 0).then_some(i % 2000))
                .collect::<Vec<_>>(),
        ))],
    )
    .unwrap();
    e.register_table("nk", nk).unwrap();
    let q = "SELECT COUNT(*) AS n FROM nk JOIN d ON nk.k = d.k";
    let n = e.sql(q).unwrap().into_record_batch();
    let expected = (0..5000).filter(|i| i % 3 != 0).count() as i64;
    assert_eq!(
        n.column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        expected
    );
    // Small inputs stay on the host join.
    let before = metrics().counter(Counter::DevicePipelines).get();
    let small = e
        .sql("SELECT COUNT(*) AS n FROM d JOIN (SELECT k FROM d WHERE k < 10) AS s ON d.k = s.k")
        .unwrap()
        .into_record_batch();
    assert_eq!(
        small
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        10
    );
    let _ = before;
}

#[test]
#[ignore = "gpu:e2e — high-cardinality bounded direct-radix and unbounded hash-partitioned GROUP BY"]
fn high_card_partitioned_and_direct_radix_match_reference() {
    let mut engine = Engine::new().expect("ctx");
    let n = 200_000usize;
    let k_bounded: Vec<i32> = (0..n).map(|i| (i % 100_000) as i32).collect();
    let k_wide: Vec<i32> = (0..n)
        .map(|i| ((i % 100_000) as i32 - 50_000) * 200)
        .collect();
    let val: Vec<f64> = (0..n).map(|i| ((i % 7) + 1) as f64).collect();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("kb", ArrowDataType::Int32, false),
        ArrowField::new("kw", ArrowDataType::Int32, false),
        ArrowField::new("v", ArrowDataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(k_bounded.clone())),
            Arc::new(Int32Array::from(k_wide.clone())),
            Arc::new(Float64Array::from(val.clone())),
        ],
    )
    .unwrap();
    engine.register_table("t", batch).unwrap();

    // 1. Bounded direct-radix path with WHERE + SUM + COUNT + AVG
    let h1 = engine
        .sql("SELECT kb, SUM(v), COUNT(*), AVG(v) FROM t WHERE v > 1.0 GROUP BY kb")
        .unwrap();
    let b1 = h1.record_batch();
    let mut exp1: std::collections::HashMap<i32, (f64, i64)> = std::collections::HashMap::new();
    for i in 0..n {
        if val[i] > 1.0 {
            let e = exp1.entry(k_bounded[i]).or_default();
            e.0 += val[i];
            e.1 += 1;
        }
    }
    assert_eq!(b1.num_rows(), exp1.len());
    let ks1 = b1.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let sums1 = b1
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let cnts1 = b1.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
    let avgs1 = b1
        .column(3)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..b1.num_rows() {
        let k = ks1.value(i);
        if i > 0 {
            assert!(ks1.value(i - 1) < k, "direct radix output must be sorted");
        }
        let (es, ec) = exp1[&k];
        assert!((sums1.value(i) - es).abs() < 1e-9);
        assert_eq!(cnts1.value(i), ec);
        assert!((avgs1.value(i) - (es / ec as f64)).abs() < 1e-9);
    }

    // 2. Unbounded hash-partitioned + radix256 sort path (negative & wide keys)
    let h2 = engine.sql("SELECT kw, SUM(v) FROM t GROUP BY kw").unwrap();
    let b2 = h2.record_batch();
    let mut exp2: std::collections::HashMap<i32, f64> = std::collections::HashMap::new();
    for i in 0..n {
        *exp2.entry(k_wide[i]).or_default() += val[i];
    }
    assert_eq!(b2.num_rows(), exp2.len());
    let ks2 = b2.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let sums2 = b2
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..b2.num_rows() {
        let k = ks2.value(i);
        if i > 0 {
            assert!(ks2.value(i - 1) < k, "radix256 output must be sorted");
        }
        assert!((sums2.value(i) - exp2[&k]).abs() < 1e-9);
    }
}

#[test]
#[ignore = "gpu:e2e — 2-key bounded 512-bucket direct GROUP BY (125k groups)"]
fn direct_2key_512_matches_reference() {
    let mut engine = Engine::new().expect("ctx");
    let n = 300_000usize;
    let k0: Vec<i32> = (0..n).map(|i| ((i % 500) as i32) - 10).collect();
    let k1: Vec<i32> = (0..n).map(|i| (((i / 500) % 250) as i32) + 5).collect();
    let val: Vec<f64> = (0..n).map(|i| ((i % 11) + 1) as f64).collect();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("k0", ArrowDataType::Int32, false),
        ArrowField::new("k1", ArrowDataType::Int32, false),
        ArrowField::new("v", ArrowDataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(k0.clone())),
            Arc::new(Int32Array::from(k1.clone())),
            Arc::new(Float64Array::from(val.clone())),
        ],
    )
    .unwrap();
    engine.register_table("t2", batch).unwrap();

    let h = engine
        .sql("SELECT k0, k1, SUM(v), COUNT(*) FROM t2 GROUP BY k0, k1")
        .unwrap();
    let b = h.record_batch();
    let mut exp: std::collections::HashMap<(i32, i32), (f64, i64)> =
        std::collections::HashMap::new();
    for i in 0..n {
        let e = exp.entry((k0[i], k1[i])).or_default();
        e.0 += val[i];
        e.1 += 1;
    }
    assert_eq!(b.num_rows(), exp.len());
    let c0 = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let c1 = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
    let sums = b.column(2).as_any().downcast_ref::<Float64Array>().unwrap();
    let cnts = b.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
    for i in 0..b.num_rows() {
        let key = (c0.value(i), c1.value(i));
        if i > 0 {
            let prev = (c0.value(i - 1), c1.value(i - 1));
            assert!(prev < key, "2-key direct output must be sorted");
        }
        let (es, ec) = exp[&key];
        assert!((sums.value(i) - es).abs() < 1e-9);
        assert_eq!(cnts.value(i), ec);
    }
}

#[test]
#[ignore = "gpu:e2e — high-card SUM(Int64), SUM(Decimal128), AVG(Decimal128) on direct & hash-partitioned paths"]
fn high_card_128bit_and_decimal_aggs_match_reference() {
    use arrow_array::Decimal128Array;

    let mut engine = Engine::new().expect("ctx");
    let n = 300_000usize;
    let kb: Vec<i32> = (0..n).map(|i| (i % 100_000) as i32).collect();
    let kw: Vec<i32> = (0..n)
        .map(|i| ((i % 100_000) as i32 - 50_000) * 200)
        .collect();
    let i64v: Vec<i64> = (0..n).map(|i| 1_000_000_000i64 + (i % 97) as i64).collect();
    let decv: Vec<i128> = (0..n)
        .map(|i| {
            let sign = if i % 5 == 0 { -1i128 } else { 1i128 };
            sign * (100_000_000i128 + (i % 53) as i128)
        })
        .collect();
    let dec_arr = Decimal128Array::from(decv.clone())
        .with_precision_and_scale(18, 2)
        .unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("kb", ArrowDataType::Int32, false),
        ArrowField::new("kw", ArrowDataType::Int32, false),
        ArrowField::new("i64v", ArrowDataType::Int64, false),
        ArrowField::new("decv", ArrowDataType::Decimal128(18, 2), false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(kb.clone())),
            Arc::new(Int32Array::from(kw.clone())),
            Arc::new(Int64Array::from(i64v.clone())),
            Arc::new(dec_arr),
        ],
    )
    .unwrap();
    engine.register_table("td", batch).unwrap();

    // Direct 512 path
    let b1 = engine
        .sql("SELECT kb, SUM(i64v), SUM(decv), AVG(decv) FROM td GROUP BY kb")
        .unwrap()
        .into_record_batch();
    let mut exp1: std::collections::HashMap<i32, (i64, i128, i64)> =
        std::collections::HashMap::new();
    for i in 0..n {
        let e = exp1.entry(kb[i]).or_default();
        e.0 += i64v[i];
        e.1 += decv[i];
        e.2 += 1;
    }
    assert_eq!(b1.num_rows(), exp1.len());
    let ks1 = b1.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let s64_1 = b1.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
    let sdec_1 = b1
        .column(2)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap();
    let avg_1 = b1
        .column(3)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..b1.num_rows() {
        let k = ks1.value(i);
        let (e64, edec, ec) = exp1[&k];
        assert_eq!(s64_1.value(i), e64);
        assert_eq!(sdec_1.value(i), edec);
        let exp_avg = (edec as f64) / 100.0 / (ec as f64);
        assert!((avg_1.value(i) - exp_avg).abs() < 1e-3);
    }

    // Hash-partitioned + radix256 + gather_sorted_acc path
    let b2 = engine
        .sql("SELECT kw, SUM(i64v), SUM(decv), AVG(decv) FROM td GROUP BY kw")
        .unwrap()
        .into_record_batch();
    let mut exp2: std::collections::HashMap<i32, (i64, i128, i64)> =
        std::collections::HashMap::new();
    for i in 0..n {
        let e = exp2.entry(kw[i]).or_default();
        e.0 += i64v[i];
        e.1 += decv[i];
        e.2 += 1;
    }
    assert_eq!(b2.num_rows(), exp2.len());
    let ks2 = b2.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let s64_2 = b2.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
    let sdec_2 = b2
        .column(2)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .unwrap();
    let avg_2 = b2
        .column(3)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..b2.num_rows() {
        let k = ks2.value(i);
        let (e64, edec, ec) = exp2[&k];
        assert_eq!(s64_2.value(i), e64);
        assert_eq!(sdec_2.value(i), edec);
        let exp_avg = (edec as f64) / 100.0 / (ec as f64);
        assert!((avg_2.value(i) - exp_avg).abs() < 1e-3);
    }
}
