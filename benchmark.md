# Craton Bolt Benchmarks (NVIDIA L40S, 12-vCPU AMD EPYC 9224)

**License:** `AGPL-3.0-only` | **Engine:** `craton-bolt` `0.13.1` (`main` @ `dd1f497`)

All measurements below were run on an **idle** host (one contender active at a time):
- **GPU:** NVIDIA L40S (49,140 MiB VRAM, CUDA 12.6, Driver 595.91.07)
- **CPU:** 12 vCPU AMD EPYC 9224, Ubuntu 24.04
- **Baremetal Contenders:** `craton-bolt` (`0.13.1`, commit `dd1f497`), `HeavyDB` (`heavydb` CUDA baremetal, commit `1978cc2cc`), `DuckDB 1.5.6` (12 threads)
- **SQL Baseline:** `PostgreSQL 18.7` (1-core and 12-thread `max_parallel_workers = 12`, `max_parallel_workers_per_gather = 11`; PostgreSQL's planner launches 1 leader + 7 parallel workers on `sales`)

> **Methodology notes:**
> - Polars was removed from all tables because it trailed both DuckDB 1.5.6 and HeavyDB across these workloads.
> - In `query_benchmarks` (50M) and `scaling_benchmarks` (1M–100M), queries return unaggregated rows; `heavysql` Thrift serialization of 50M–100M rows is omitted (`—`).

---

## 1. Compute-Bound CUDA Kernels (`compute_benchmarks`, 10M rows, Float64)

| Query | Craton Bolt (GPU) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) | Bolt vs PG (12T) |
|---|---:|---:|---:|---:|---:|---:|
| `c1_fma_sum` | **0.414 ms** (413.71 µs) | 12.00 ms | 20.04 ms | 266.58 ms | 1,203.45 ms | **644×** |
| `c2_poly4_sum` | **0.127 ms** (126.86 µs) | 12.00 ms | 28.90 ms | 326.88 ms | 1,457.31 ms | **2,577×** |
| `c3_sphere_filter_sum` | **0.336 ms** (336.23 µs) | 12.00 ms | 37.09 ms | 260.12 ms | 1,119.08 ms | **774×** |
| `c4_weighted_sum` | **0.426 ms** (425.61 µs) | 11.00 ms | 38.44 ms | 305.03 ms | 1,383.60 ms | **717×** |
| `c5_filtered_fma_sum` | **0.417 ms** (416.63 µs) | 10.00 ms | 31.87 ms | 212.08 ms | 935.00 ms | **509×** |
| `c6_poly12_sum` | **0.290 ms** (289.95 µs) | 17.00 ms | 97.13 ms | 449.22 ms | 2,091.86 ms | **1,549×** |

---

## 2. h2o.ai `GROUP BY` Suite (`olap_benchmarks`, 10M rows)

| Query | Craton Bolt (GPU) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_low_card_sum` (100 groups) | **3.79 ms** | 12.00 ms | 12.68 ms | 319.26 ms | 1,702.51 ms |
| `q2_med_card_2sum` (10K groups) | **6.47 ms** | 87.00 ms | 57.98 ms | 372.92 ms | 1,980.05 ms |
| `q3_two_key_sum` (1M groups) | 51.71 ms | **14.00 ms** | 51.84 ms | 2,313.74 ms | 2,140.50 ms |
| `q4_low_card_3avg` (100 groups) | **11.83 ms** | 13.00 ms | 16.95 ms | 433.68 ms | 2,080.67 ms |
| `q5_high_card_sum` (1M groups) | 106.59 ms | **10.00 ms** | 367.98 ms | 3,609.90 ms | 3,107.66 ms |

---

## 3. 50M-Row Arithmetic & Filtering (`query_benchmarks`)

| Query | Craton Bolt (GPU) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|
| `proj` | 691.74 ms | **392.45 ms** | 4,712.45 ms | 4,994.19 ms |
| `arith` | **689.88 ms** | 2,573.99 ms | 10,345.39 ms | 10,477.59 ms |
| `filtered` | **168.55 ms** | 406.19 ms | 3,332.76 ms | 3,342.54 ms |

---

## 4. Scaling (`scaling_benchmarks`, Filter + Arithmetic Projection)

| Scale | Craton Bolt (GPU) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|
| 1M rows | **5.68 ms** | 7.77 ms | 113.08 ms | 113.35 ms |
| 10M rows | **99.86 ms** | 103.00 ms | 1,120.98 ms | 1,120.95 ms |
| 100M rows | **1,010.90 ms** | 1,046.58 ms | 11,175.06 ms | 11,432.95 ms |

---

## 5. 14-Column Sales OLAP Suite (`Q1–Q7`, 1M / 10M / 100M rows)

Schema adds `store_lat REAL`, `store_lon REAL` (`q6_geo_distance_agg`), and `unit_margin NUMERIC(10, 4)` / `Decimal128(10, 4)` (`q7_decimal_settlement`) to the 11-column sales table.

> **Important architectural note:** `bolt_sales_bench` (baremetal standalone example) calls `engine.execute_sql(sql)` over Parquet-loaded Arrow batches, which hits the DataFusion-backed execution path (`2,016 ms` for `q1` at 100M) rather than the resident-VRAM PTX path used by `compute_benchmarks` above and `pg_bolt` (`16.22 ms` for `q1` at 100M). Both paths are shown honestly; grouped `Decimal128` (`GROUP BY` over `NUMERIC`) currently overflows Bolt's GPU hash table, so `q7` tests scalar `SUM(unit_margin * quantity)`.

### 100M Rows (Median Execution Time, ms)

| Query | Craton Bolt (`bolt_sales_bench`) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_article_region_net` | 2,016.44 ms | **14.00 ms** | 140.26 ms | 2,030.28 ms | 14,942.81 ms |
| `q2_region_category_rev` | 5,620.70 ms | **22.00 ms** | 388.03 ms | 3,074.43 ms | 22,407.97 ms |
| `q3_store_profit` | 4,464.69 ms | **17.00 ms** | 396.53 ms | 3,105.41 ms | 22,856.78 ms |
| `q4_scalar_audit` | 1,166.94 ms | **25.00 ms** | 358.14 ms | 2,185.89 ms | 14,478.51 ms |
| `q5_customer_ltv` | 1,999.26 ms | **13.00 ms** | 1,032.07 ms | 6,329.47 ms | 27,711.91 ms |
| `q6_geo_distance_agg` (`Float32` GPS) | 1,005.62 ms | **14.00 ms** | 439.99 ms | 2,047.40 ms | 10,385.81 ms |
| `q7_decimal_settlement` (`Decimal128`) | 998.51 ms | **17.00 ms** | 110.41 ms | 4,127.38 ms | 23,547.84 ms |
| **Table Load / Register** | 15.50s load / 781 ms VRAM reg | 34.02s COPY | **9.15s** | 150.94s COPY+VACUUM | 150.94s COPY+VACUUM |

### 10M Rows (Median Execution Time, ms)

| Query | Craton Bolt (`bolt_sales_bench`) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_article_region_net` | 201.32 ms | **11.00 ms** | 20.92 ms | 267.53 ms | 1,455.08 ms |
| `q2_region_category_rev` | 566.05 ms | **16.00 ms** | 75.42 ms | 423.65 ms | 2,214.35 ms |
| `q3_store_profit` | 434.46 ms | **14.00 ms** | 45.18 ms | 424.85 ms | 2,282.84 ms |
| `q4_scalar_audit` | 117.73 ms | **15.00 ms** | 42.27 ms | 277.83 ms | 1,442.56 ms |
| `q5_customer_ltv` | 265.67 ms | **12.00 ms** | 248.20 ms | 2,895.94 ms | 2,882.65 ms |
| `q6_geo_distance_agg` (`Float32` GPS) | 104.49 ms | **16.00 ms** | 54.74 ms | 212.74 ms | 1,096.11 ms |
| `q7_decimal_settlement` (`Decimal128`) | 104.12 ms | **10.00 ms** | 16.20 ms | 432.27 ms | 2,380.18 ms |
| **Table Load / Register** | 1.54s load / 73.55 ms VRAM reg | 2.43s COPY | **0.96s** | 14.93s COPY+VACUUM | 14.93s COPY+VACUUM |

### 1M Rows (Median Execution Time, ms)

| Query | Craton Bolt (`bolt_sales_bench`) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | PostgreSQL 18.7 (1T) |
|---|---:|---:|---:|---:|---:|
| `q1_article_region_net` | 23.80 ms | 16.00 ms | **6.28 ms** | 53.08 ms | 146.86 ms |
| `q2_region_category_rev` | 93.11 ms | **20.00 ms** | 20.64 ms | 74.07 ms | 227.15 ms |
| `q3_store_profit` | 72.96 ms | 16.00 ms | **14.91 ms** | 72.66 ms | 228.32 ms |
| `q4_scalar_audit` | 12.89 ms | 13.00 ms | **10.84 ms** | 49.05 ms | 148.01 ms |
| `q5_customer_ltv` | 108.91 ms | **10.00 ms** | 96.74 ms | 308.48 ms | 305.28 ms |
| `q6_geo_distance_agg` (`Float32` GPS) | **10.35 ms** | 14.00 ms | 13.99 ms | 42.09 ms | 110.66 ms |
| `q7_decimal_settlement` (`Decimal128`) | 9.33 ms | 8.00 ms | **2.75 ms** | 71.36 ms | 238.02 ms |
| **Table Load / Register** | 100.34 ms load / 17.07 ms VRAM reg | 0.68s COPY | **0.55s** | 1.84s COPY+VACUUM | 1.84s COPY+VACUUM |
