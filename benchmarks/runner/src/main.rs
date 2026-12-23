use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::sync::Arc;
use std::time::Instant;

use arrow::compute::{cast, concat_batches};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::util::display::array_value_to_string;
use arrow_array::RecordBatch;
use craton_bolt::Engine;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

fn normalize_batch(batch: RecordBatch) -> RecordBatch {
    let mut fields = Vec::with_capacity(batch.num_columns());
    let mut cols = Vec::with_capacity(batch.num_columns());
    for (f, c) in batch.schema().fields().iter().zip(batch.columns().iter()) {
        let target = match f.data_type() {
            DataType::Int8 | DataType::Int16 | DataType::UInt8 | DataType::UInt16 => Some(DataType::Int32),
            DataType::UInt32 | DataType::UInt64 => Some(DataType::Int64),
            DataType::LargeUtf8 => Some(DataType::Utf8),
            _ => None,
        };
        if let Some(dt) = target {
            let casted = cast(c, &dt).unwrap_or_else(|e| panic!("cast {} to {dt:?}: {e}", f.name()));
            fields.push(Arc::new(Field::new(f.name().to_lowercase(), dt, f.is_nullable())));
            cols.push(casted);
        } else {
            fields.push(Arc::new(Field::new(f.name().to_lowercase(), f.data_type().clone(), f.is_nullable())));
            cols.push(c.clone());
        }
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).expect("rebuild batch")
}

fn load_parquet(paths: &[String]) -> RecordBatch {
    let mut batches = Vec::new();
    let mut schema = None;
    for p in paths {
        let file = File::open(p).unwrap_or_else(|e| panic!("open {p}: {e}"));
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap_or_else(|e| panic!("parquet builder {p}: {e}"))
            .with_batch_size(1_048_576);
        let reader = builder.build().expect("build parquet reader");
        for r in reader {
            let nb = normalize_batch(r.expect("read batch"));
            if schema.is_none() {
                schema = Some(nb.schema());
            }
            batches.push(nb);
        }
    }
    let schema = schema.expect("at least one parquet file");
    concat_batches(&schema, &batches).expect("concat batches")
}

fn batch_to_rows(batch: &RecordBatch) -> Vec<Vec<String>> {
    let mut out = Vec::with_capacity(batch.num_rows());
    for r in 0..batch.num_rows() {
        let mut row = Vec::with_capacity(batch.num_columns());
        for c in 0..batch.num_columns() {
            row.push(array_value_to_string(batch.column(c), r).unwrap_or_else(|_| "NULL".into()));
        }
        out.push(row);
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut tables: Vec<(String, Vec<String>)> = Vec::new();
    let mut queries_path = String::new();
    let mut oracle_path: Option<String> = None;
    let mut iters: usize = 5;
    let mut explain_only = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--table" => {
                i += 1;
                let spec = &args[i];
                let (name, paths) = spec.split_once('=').expect("--table name=path1,path2");
                tables.push((name.to_string(), paths.split(',').map(|s| s.to_string()).collect()));
            }
            "--queries" => { i += 1; queries_path = args[i].clone(); }
            "--oracle" => { i += 1; oracle_path = Some(args[i].clone()); }
            "--iters" => { i += 1; iters = args[i].parse().expect("iters"); }
            "--explain" => { explain_only = true; }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let oracle: Option<HashMap<String, Vec<Vec<String>>>> = oracle_path.map(|p| {
        let txt = fs::read_to_string(&p).expect("read oracle");
        serde_json::from_str(&txt).expect("parse oracle")
    });

    let mut engine = Engine::new().expect("Engine::new");
    let t_total_load = Instant::now();
    for (name, paths) in &tables {
        let t0 = Instant::now();
        let batch = load_parquet(paths);
        let rows = batch.num_rows();
        let read_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        engine.register_table(name, batch).unwrap_or_else(|e| panic!("register {name}: {e}"));
        let reg_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!("LOADED {name}: {rows} rows (parquet={read_ms:.1}ms, register={reg_ms:.1}ms)");
    }
    eprintln!("TOTAL_LOAD_MS={:.1}", t_total_load.elapsed().as_secs_f64() * 1000.0);

    let qtext = fs::read_to_string(&queries_path).expect("read queries json");
    let queries: Vec<serde_json::Value> = serde_json::from_str(&qtext).expect("parse queries json");
    let mut results = Vec::new();
    let mut all_ok = true;
    let mut med_vals = Vec::new();

    for q in &queries {
        let name = q["name"].as_str().unwrap();
        let sql = q["sql"].as_str().unwrap();
        if explain_only {
            println!("=== {name} ===\n{}", engine.explain_sql(sql).unwrap_or_else(|e| format!("ERR: {e}")));
            continue;
        }
        let t_cold = Instant::now();
        match engine.sql(sql) {
            Ok(res) => {
                let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
                let batch = res.into_record_batch();
                let out_rows = batch.num_rows();
                let mut verify_status = "skip".to_string();
                if let Some(ref map) = oracle {
                    if let Some(expected) = map.get(name) {
                        let got = batch_to_rows(&batch);
                        if &got == expected {
                            verify_status = "PASS".to_string();
                        } else {
                            all_ok = false;
                            verify_status = format!(
                                "MISMATCH(got {} rows {:?} vs exp {} rows {:?})",
                                got.len(), got.first(), expected.len(), expected.first()
                            );
                        }
                    }
                }
                let mut warm = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    let r = engine.sql(sql).expect("warm query");
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let _ = r.num_rows();
                    warm.push(ms);
                }
                warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = warm[warm.len() / 2];
                let min = warm[0];
                med_vals.push(med);
                eprintln!("  {name:6} cold={cold_ms:8.2}ms  med={med:8.2}ms  min={min:8.2}ms  rows={out_rows:4}  [{verify_status}]");
                results.push(serde_json::json!({
                    "name": name, "status": "ok", "verify": verify_status,
                    "cold_ms": cold_ms, "median_ms": med, "min_ms": min, "rows": out_rows
                }));
            }
            Err(e) => {
                all_ok = false;
                let es = e.to_string();
                eprintln!("  {name:6} ERR: {es}");
                results.push(serde_json::json!({"name": name, "status": "error", "error": es}));
            }
        }
    }
    if !explain_only && !med_vals.is_empty() {
        let gmean = (med_vals.iter().map(|v| v.ln()).sum::<f64>() / med_vals.len() as f64).exp();
        eprintln!("GEOMEAN ({} queries): {:.2} ms  (all_verified={})", med_vals.len(), gmean, all_ok);
    }
    if !explain_only {
        println!("{}", serde_json::to_string_pretty(&results).unwrap());
    }
    if !all_ok {
        std::process::exit(2);
    }
}
