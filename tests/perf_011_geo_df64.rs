// SPDX-License-Identifier: AGPL-3.0-only

//! PERF-011 (`q6_geo_distance_agg`): Float32-promoted-to-Float64 arithmetic
//! evaluated via double-float (`f32`-pair) + VEC4 `pred_shared_ops` register reuse
//! must match host `f64` computation.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{Array, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use craton_bolt::Engine;

#[test]
#[ignore = "gpu: df64 + pred_shared_ops reuse matches host f64 reference"]
fn q6_geo_distance_matches_host() {
    let n = 400_000usize;
    let mut s = 0x9E37_79B9u64;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let region: Vec<i32> = (0..n).map(|_| (next() % 100) as i32).collect();
    let lat: Vec<f32> = (0..n)
        .map(|_| 25.0 + (next() % 25_000) as f32 / 1000.0)
        .collect();
    let lon: Vec<f32> = (0..n)
        .map(|_| -125.0 + (next() % 55_000) as f32 / 1000.0)
        .collect();

    let mut engine = Engine::new().unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("region_id", DataType::Int32, false),
            Field::new("store_lat", DataType::Float32, false),
            Field::new("store_lon", DataType::Float32, false),
        ])),
        vec![
            Arc::new(Int32Array::from(region.clone())),
            Arc::new(Float32Array::from(lat.clone())),
            Arc::new(Float32Array::from(lon.clone())),
        ],
    )
    .unwrap();
    engine.register_table("sales", batch).unwrap();

    let res = engine
        .sql(
            "SELECT region_id, COUNT(*) AS nearby_orders, \
                    SUM(((store_lat - 37.7749) * (store_lat - 37.7749)) + ((store_lon + 122.4194) * (store_lon + 122.4194)) * 0.625) AS dist_sq_sum \
             FROM sales \
             WHERE ((store_lat - 37.7749) * (store_lat - 37.7749)) + ((store_lon + 122.4194) * (store_lon + 122.4194)) * 0.625 < 25.0 \
             GROUP BY region_id ORDER BY region_id",
        )
        .unwrap()
        .into_record_batch();

    let mut expected: BTreeMap<i32, (i64, f64)> = BTreeMap::new();
    for i in 0..n {
        let dla = lat[i] as f64 - 37.7749;
        let dlo = lon[i] as f64 + 122.4194;
        let d2 = dla * dla + dlo * dlo * 0.625;
        if d2 < 25.0 {
            let e = expected.entry(region[i]).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += d2;
        }
    }

    assert_eq!(res.num_rows(), expected.len());
    let r_col = res.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
    let c_col = res.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
    let s_col = res
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for (row, (&exp_r, &(exp_c, exp_s))) in expected.iter().enumerate() {
        assert_eq!(r_col.value(row), exp_r);
        assert_eq!(c_col.value(row), exp_c, "region {exp_r} count");
        assert!(
            (s_col.value(row) - exp_s).abs() <= 1e-9 * exp_s.abs().max(1.0),
            "region {exp_r}: got {}, expected {exp_s}",
            s_col.value(row)
        );
    }
}
