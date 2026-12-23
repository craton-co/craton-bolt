# Craton Bolt Benchmarks

## Reproducing Benchmarks & Comparison Rules

All benchmark suites live in [`benchmarks/`](benchmarks/README.md) with a one-command Docker GPU runner and exact DuckDB oracles:

```bash
# 1. Download ClickBench 5M Parquet + generate DuckDB oracle (cached in Docker volume)
docker compose -f benchmarks/docker/docker-compose.yml run --rm bench \
  bash /workspace/benchmarks/scripts/fetch_data.sh /data

# 2. Run craton-bolt (verified against DuckDB oracle)
docker compose -f benchmarks/docker/docker-compose.yml run --rm bench \
  bolt_bench --table hits=/data/clickbench/hits_5m.parquet \
    --queries /workspace/benchmarks/queries/clickbench.json \
    --oracle /data/clickbench/cb_5m_oracle.json --iters 5

# 3. Run in-process DuckDB and Polars on the exact same Parquet & queries
docker compose -f benchmarks/docker/docker-compose.yml run --rm bench \
  python3 /workspace/benchmarks/scripts/bench_engines.py --engine duckdb,polars \
    --table hits=/data/clickbench/hits_5m.parquet \
    --queries /workspace/benchmarks/queries/clickbench.json --iters 5
```

### Benchmark Policy
- **Engine vs. Engine (in-process, warm RAM/VRAM, zero network/Thrift overhead)**: benchmark `craton-bolt` directly against `DuckDB` (in-process), `Polars` (in-process CPU + optional GPU/cuDF), and `HeavyDB` (server execution time).
- **Extension vs. Full DBs / Host Engines**:
  - `pg_bolt` vs. PostgreSQL (1T & 12T), `pg_duckdb`, HeavyDB
  - `duckdb-bolt` vs. DuckDB, HeavyDB
  - `craton-spark` vs. Apache Spark (vanilla CPU), NVIDIA RAPIDS Accelerator for Apache Spark (`spark-rapids`), Apache DataFusion Comet, and HeavyDB / ClickHouse
- **Standard 3-Tier Suite**: **SSB SF=10** (star-schema joins, 60M rows) + **ClickBench** (wide-table strings/Top-K/distinct, 105 cols) + **Criterion** (`h2o.ai` GROUP BY, `Float64` compute fusion, `1M–100M` row-output scaling).

---

## Latest RTX 2060 (12 GB) Headline Results (`craton-bolt` `0.16.2`)

| Suite | `craton-bolt` `0.16.2` | `DuckDB 2.0` (32T) | `HeavyDB` (Exec) |
|---|---:|---:|---:|
| **SSB SF=10** (13 queries, 60M rows, geomean) | **16.82 ms** | 60.48 ms | 40.97 ms |
| **ClickBench 5M** (33 common queries, geomean) | **10.75 ms** | ~18.5 ms | — |
| **Scaling 100M** (`fused_filter_projection`, ~75M out) | **69.26 ms** | — | 361.00 ms |

---

## Historical L40S Baseline (NVIDIA L40S, 12-vCPU AMD EPYC 9224)

**License:** `Apache-2.0` | **Engine:** `craton-bolt` `0.15.0` (`dev` @ `81297fa`)

All L40S measurements below were run on an **idle** host (one contender active at a time):
- **GPU:** NVIDIA L40S (49,140 MiB VRAM, CUDA 12.6, Driver 595.91.07)
- **CPU:** 12 vCPU AMD EPYC, Ubuntu 22.04 (`craton-bolt` `0.15.0` rebench) / Ubuntu 24.04 (baseline contenders)
- **Baremetal Contenders:** `craton-bolt` (`0.15.0`, `dev` @ `81297fa`), `HeavyDB` (`heavydb` CUDA baremetal, commit `1978cc2cc`), `DuckDB 1.5.6` (12 threads)
- **SQL Baseline:** `PostgreSQL 18.7` (1-core and 12-thread `max_parallel_workers = 12`, `max_parallel_workers_per_gather = 11`; PostgreSQL's planner launches 1 leader + 7 parallel workers on `sales`)

> **Methodology notes:**
> - Polars was removed from all tables because it trailed both DuckDB 1.5.6 and HeavyDB across these workloads.
> - In `query_benchmarks` (50M) and `scaling_benchmarks` (1M–100M), queries return unaggregated rows; `heavysql` Thrift serialization of 50M–100M rows is omitted (`—`).

---

## 1. Compute-Bound CUDA Kernels (`compute_benchmarks`, 10M rows, Float64)

| Query | Craton Bolt (GPU) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) | Bolt vs PG (12T) |
|---|---:|---:|---:|---:|---:|---:|
| `c1_fma_sum` | **0.468 ms** (467.64 µs) | 12.00 ms | 20.04 ms | 266.58 ms | 1,203.45 ms | **570×** |
| `c2_poly4_sum` | **0.133 ms** (133.38 µs) | 12.00 ms | 28.90 ms | 326.88 ms | 1,457.31 ms | **2,451×** |
| `c3_sphere_filter_sum` | **0.363 ms** (363.45 µs) | 12.00 ms | 37.09 ms | 260.12 ms | 1,119.08 ms | **716×** |
| `c4_weighted_sum` | **0.470 ms** (470.24 µs) | 11.00 ms | 38.44 ms | 305.03 ms | 1,383.60 ms | **649×** |
| `c5_filtered_fma_sum` | **0.466 ms** (466.40 µs) | 10.00 ms | 31.87 ms | 212.08 ms | 935.00 ms | **455×** |
| `c6_poly12_sum` | **0.311 ms** (311.19 µs) | 17.00 ms | 97.13 ms | 449.22 ms | 2,091.86 ms | **1,444×** |

---

## 2. h2o.ai `GROUP BY` Suite (`olap_benchmarks`, 10M rows)

| Query | Craton Bolt (GPU) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_low_card_sum` (100 groups) | **0.092 ms** (91.64 µs) | 12.00 ms | 12.68 ms | 319.26 ms | 1,702.51 ms |
| `q2_med_card_2sum` (10K groups) | **0.559 ms** (559.33 µs) | 87.00 ms | 57.98 ms | 372.92 ms | 1,980.05 ms |
| `q3_two_key_sum` (1M groups) | **1.97 ms** | 14.00 ms | 51.84 ms | 2,313.74 ms | 2,140.50 ms |
| `q4_low_card_3avg` (100 groups) | **0.637 ms** (637.03 µs) | 13.00 ms | 16.95 ms | 433.68 ms | 2,080.67 ms |
| `q5_high_card_sum` (1M groups) | **7.95 ms** | 10.00 ms | 367.98 ms | 3,609.90 ms | 3,107.66 ms |

---

## 3. 50M-Row Arithmetic & Filtering (`query_benchmarks`)

| Query | Craton Bolt (GPU) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|
| `proj` | **0.001 ms** (1.13 µs) | 392.45 ms | 4,712.45 ms | 4,994.19 ms |
| `arith` | **18.02 ms** | 2,573.99 ms | 10,345.39 ms | 10,477.59 ms |
| `filtered` | **13.64 ms** | 406.19 ms | 3,332.76 ms | 3,342.54 ms |

---

## 4. Scaling (`scaling_benchmarks`, Filter + Arithmetic Projection)

| Scale | Craton Bolt (GPU) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|
| 1M rows | **0.355 ms** (354.55 µs) | 7.77 ms | 113.08 ms | 113.35 ms |
| 10M rows | **3.10 ms** | 103.00 ms | 1,120.98 ms | 1,120.95 ms |
| 100M rows | — | 1,046.58 ms | 11,175.06 ms | 11,432.95 ms |

---

## 5. 14-Column Sales OLAP Suite (`Q1–Q7`, 1M / 10M / 100M rows)

Schema adds `store_lat REAL`, `store_lon REAL` (`q6_geo_distance_agg`), and `unit_margin NUMERIC(10, 4)` / `Decimal128(10, 4)` (`q7_decimal_settlement`) to the 11-column sales table.

> **Note:** `bolt_sales_bench` registers the Parquet-loaded table into resident VRAM (`register_table_gpu`) and runs the fused PTX execution path end-to-end.

### 100M Rows (Median Execution Time, ms)

| Query | Craton Bolt (`bolt_sales_bench`) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_article_region_net` | **1.08 ms** | 14.00 ms | 140.26 ms | 2,030.28 ms | 14,942.81 ms |
| `q2_region_category_rev` | **3.99 ms** | 22.00 ms | 388.03 ms | 3,074.43 ms | 22,407.97 ms |
| `q3_store_profit` | **1.74 ms** | 17.00 ms | 396.53 ms | 3,105.41 ms | 22,856.78 ms |
| `q4_scalar_audit` | **1.48 ms** | 25.00 ms | 358.14 ms | 2,185.89 ms | 14,478.51 ms |
| `q5_customer_ltv` | **1.89 ms** | 13.00 ms | 1,032.07 ms | 6,329.47 ms | 27,711.91 ms |
| `q6_geo_distance_agg` (`Float32` GPS) | **1.36 ms** | 14.00 ms | 439.99 ms | 2,047.40 ms | 10,385.81 ms |
| `q7_decimal_settlement` (`Decimal128`) | **1.36 ms** | 17.00 ms | 110.41 ms | 4,127.38 ms | 23,547.84 ms |
| **Table Load / Register** | 21.69s load / 2.35s VRAM reg | 34.02s COPY | **9.15s** | 150.94s COPY+VACUUM | 150.94s COPY+VACUUM |

### 10M Rows (Median Execution Time, ms)

| Query | Craton Bolt (`bolt_sales_bench`) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_article_region_net` | **0.13 ms** | 11.00 ms | 20.92 ms | 267.53 ms | 1,455.08 ms |
| `q2_region_category_rev` | **0.58 ms** | 16.00 ms | 75.42 ms | 423.65 ms | 2,214.35 ms |
| `q3_store_profit` | **0.38 ms** | 14.00 ms | 45.18 ms | 424.85 ms | 2,282.84 ms |
| `q4_scalar_audit` | **0.13 ms** | 15.00 ms | 42.27 ms | 277.83 ms | 1,442.56 ms |
| `q5_customer_ltv` | **0.53 ms** | 12.00 ms | 248.20 ms | 2,895.94 ms | 2,882.65 ms |
| `q6_geo_distance_agg` (`Float32` GPS) | **0.19 ms** | 16.00 ms | 54.74 ms | 212.74 ms | 1,096.11 ms |
| `q7_decimal_settlement` (`Decimal128`) | **0.07 ms** | 10.00 ms | 16.20 ms | 432.27 ms | 2,380.18 ms |
| **Table Load / Register** | 2.03s load / 237.54 ms VRAM reg | 2.43s COPY | **0.96s** | 14.93s COPY+VACUUM | 14.93s COPY+VACUUM |

### 1M Rows (Median Execution Time, ms)

| Query | Craton Bolt (`bolt_sales_bench`) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_article_region_net` | **0.10 ms** | 16.00 ms | 6.28 ms | 53.08 ms | 146.86 ms |
| `q2_region_category_rev` | **0.24 ms** | 20.00 ms | 20.64 ms | 74.07 ms | 227.15 ms |
| `q3_store_profit` | **0.26 ms** | 16.00 ms | 14.91 ms | 72.66 ms | 228.32 ms |
| `q4_scalar_audit` | **0.09 ms** | 13.00 ms | 10.84 ms | 49.05 ms | 148.01 ms |
| `q5_customer_ltv` | **0.30 ms** | 10.00 ms | 96.74 ms | 308.48 ms | 305.28 ms |
| `q6_geo_distance_agg` (`Float32` GPS) | **0.14 ms** | 14.00 ms | 13.99 ms | 42.09 ms | 110.66 ms |
| `q7_decimal_settlement` (`Decimal128`) | **0.05 ms** | 8.00 ms | 2.75 ms | 71.36 ms | 238.02 ms |
| **Table Load / Register** | 125.91 ms load / 38.93 ms VRAM reg | 0.68s COPY | **0.55s** | 1.84s COPY+VACUUM | 1.84s COPY+VACUUM |

---

## 6. Local RTX 2060 (12 GB) Head-to-Head: Unaggregated Row-Output Suites (`Craton Bolt` `0.15.0` vs. `HeavyDB`)

Run on an idle local **NVIDIA GeForce RTX 2060 (12,288 MiB VRAM)** comparing `craton-bolt` `0.15.0` (end-to-end Arrow `RecordBatch` output) against `HeavyDB` (`heavydb:cuda` Docker container, `heavysql -t -q`, reporting both server-side `Execution time` and client `Total time` including Thrift row serialization).

### 50M-Row Arithmetic & Filtering (`query_benchmarks`)

| Query | `Craton Bolt` (E2E Arrow) | `HeavyDB` Exec (Server) | `HeavyDB` Total (incl. Thrift) | Bolt vs HeavyDB (Exec / Total) |
|---|---:|---:|---:|---:|
| `proj` (passthrough, 50M) | **177.52 ms** | 271.00 ms | 5,830.00 ms | **1.53×** / **32.8×** |
| `arith` (20-op chain, 50M) | **174.14 ms** | 465.00 ms | 5,419.00 ms | **2.67×** / **31.1×** |
| `filtered` (~12.5M rows) | **75.86 ms** | 328.00 ms | 1,661.00 ms | **4.32×** / **21.9×** |

- HeavyDB 50M `COPY`: `6.37s`; cold `exec`: `676.00 ms` (`proj`), `952.00 ms` (`arith`), `509.00 ms` (`filtered`).

### Scaling (`scaling_benchmarks` — `fused_filter_projection`, 1M / 10M / 100M)

| Scale | `Craton Bolt` (E2E Arrow, `0.16.1`) | `HeavyDB` Exec (Server) | `HeavyDB` Total (incl. Thrift) | Bolt vs HeavyDB (Exec / Total) |
|---|---:|---:|---:|---:|
| 1M rows (~750K out) | **0.99 ms** | 40.00 ms | 106.00 ms | **40.4×** / **107×** |
| 10M rows (~7.5M out) | **7.32 ms** | 138.00 ms | 877.00 ms | **18.9×** / **120×** |
| 100M rows (~75M out) | **69.26 ms** | 361.00 ms | 8,365.00 ms | **5.21×** / **121×** |

- HeavyDB `COPY`: `0.5s` (1M), `1.5s` (10M), `12.8s` (100M); cold `exec`: `444.00 ms` (1M), `642.00 ms` (10M), `1,597.00 ms` (100M).
