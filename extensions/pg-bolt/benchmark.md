# `pg_bolt` Benchmarks (Docker Containers on NVIDIA L40S)

**License:** `AGPL-3.0-only` | **Extension:** `pg_bolt` `0.3.1` (`perf/reduce-extension-gaps` @ `ebad120`) + `craton-bolt` `0.15.0` (`dev` @ `81297fa`)

All L40S measurements below were run inside Docker containers on an **idle** host (one container active at a time):
- **GPU:** NVIDIA L40S (49,140 MiB VRAM, CUDA 12.6, Driver 595.91.07)
- **CPU:** 12 vCPU AMD EPYC, Ubuntu 22.04 (`pg_bolt` rebench) / Ubuntu 24.04 (baseline contenders)
- **Container Contenders:**
  - `pg_bolt` `0.3.1` (`PostgreSQL 18.7`, `shared_buffers = 16GB`, `work_mem = 256MB`, `--shm-size=8g`, `--gpus all`)
  - `pg_duckdb` (`pgduckdb/pgduckdb:18-main`, `SET duckdb.force_execution = true`)
  - `HeavyDB` (`heavydb:cuda` built from `1978cc2cc`, `--gpus all`)
  - `PostgreSQL 18.7` (`1-core` and `12-thread` `max_parallel_workers = 12`, `max_parallel_workers_per_gather = 11`; PostgreSQL's planner launches 1 leader + 7 workers on `sales`)

> **Methodology notes:**
> - Polars was removed from all tables because it trailed both DuckDB and HeavyDB across these workloads.
> - `pg_duckdb` was timed with `\timing on` + `\o /dev/null` in `psql` because `EXPLAIN (ANALYZE, FORMAT JSON)` does not execute the DuckDB plan node.
> - `pg_bolt` `CustomScan` attaches transparently (`cs=True`) to all 7 Sales queries (`Q1–Q7`) and all 11 Criterion queries below. `pg_bolt` IPC (`bolt.query_json(...)`) executes SQL inside the persistent `pg_bolt` GPU background worker over shared memory and returns JSONB.

---

## 1. 14-Column Sales OLAP Suite (`Q1–Q7`, 100M Rows)

Schema adds `store_lat REAL`, `store_lon REAL` (`q6_geo_distance_agg`), and `unit_margin NUMERIC(10, 4)` (`q7_decimal_settlement`).

| Query | PostgreSQL 18.7 (1T) | PostgreSQL 18.7 (12T) | `pg_duckdb` (Docker) | `HeavyDB` (Docker) | `pg_bolt` `CustomScan` / IPC (Warm) | `pg_bolt` CS vs PG (12T) | Break-Even vs PG (12T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `q1_article_region_net` | 14,942.81 ms | 2,030.28 ms | 6,440.54 ms | 16.00 ms | **1.33 ms** / 8.46 ms | **1,527×** | 68 queries |
| `q2_region_category_rev` | 22,407.97 ms | 3,074.43 ms | 7,408.82 ms | 24.00 ms | **4.24 ms** / 23.49 ms | **725×** | 45 queries |
| `q3_store_profit` | 22,856.78 ms | 3,105.41 ms | 11,458.85 ms | 17.00 ms | **2.10 ms** / 10.75 ms | **1,479×** | 45 queries |
| `q4_scalar_audit` | 14,478.51 ms | 2,185.89 ms | 8,081.44 ms | 26.00 ms | **0.98 ms** / 9.19 ms | **2,231×** | 63 queries |
| `q5_customer_ltv` (500K groups) | 27,711.91 ms | 6,329.47 ms | 9,430.58 ms | **14.00 ms** | 133.89 ms / 1,349.54 ms | **47.3×** | 23 queries |
| `q6_geo_distance_agg` (`Float32` GPS) | 10,385.81 ms | 2,047.40 ms | 8,847.04 ms | 16.00 ms | **2.27 ms** / 10.81 ms | **902×** | 67 queries |
| `q7_decimal_settlement` (`NUMERIC`) | 23,547.84 ms | 4,127.38 ms | 11,138.34 ms | 20.00 ms | **1.72 ms** / 10.69 ms | **2,400×** | 34 queries |
| **Table Load / Import** | 150.94s COPY | 150.94s COPY | 152.32s COPY | **34.30s COPY** | 122.98s `load_table` | — | — |

- **Cold first-query latency at 100M (`q1`):** `13,735.85 ms` IPC (includes initial GPU upload/JIT), dropping to `8.46 ms` warm IPC / `1.33 ms` `CustomScan`; `q1–q4, q6–q7` `CustomScan` medians are `0.98–4.24 ms`.
- **VRAM footprint:** `nvidia-smi` delta after `bolt.load_table('public.sales', 'sales')` was `44 MiB` (1M), `430 MiB` (10M), and `516 MiB` (100M), expanding to `4,140 MiB` delta (`5,065 MiB` total VRAM) after the first cold query at 100M.
- **Data-type takeaway:** `Float64`, `Float32`, and `NUMERIC(10, 4)` (`q1–q4`, `q6–q7`) all run on GPU via `CustomScan` at **725×–2,400×** over 12-thread PostgreSQL 18.7, beating HeavyDB Docker (`16–26 ms`) across those six queries.

---

## 2. 14-Column Sales OLAP Suite (`Q1–Q7`, 10M & 1M Rows)

### 10M Rows (`bolt.load_table`: 13.20s)

| Query | PG 18.7 (1T) | PG 18.7 (12T) | `pg_duckdb` | `HeavyDB` (Docker) | `pg_bolt` `CustomScan` / IPC | `pg_bolt` CS vs PG (12T) |
|---|---:|---:|---:|---:|---:|---:|
| `q1_article_region_net` | 1,455.08 ms | 267.53 ms | 687.63 ms | 10.00 ms | **0.58 ms** / 9.38 ms | **461×** |
| `q2_region_category_rev` | 2,214.35 ms | 423.65 ms | 851.01 ms | 14.00 ms | **1.93 ms** / 21.59 ms | **220×** |
| `q3_store_profit` | 2,282.84 ms | 424.85 ms | 968.13 ms | 12.00 ms | **0.96 ms** / 11.67 ms | **443×** |
| `q4_scalar_audit` | 1,442.56 ms | 277.83 ms | 854.27 ms | 12.00 ms | **0.53 ms** / 9.44 ms | **524×** |
| `q5_customer_ltv` | 2,882.65 ms | 2,895.94 ms | 1,066.35 ms | **9.00 ms** | 139.76 ms / 1,682.08 ms | **20.7×** |
| `q6_geo_distance_agg` | 1,096.11 ms | 212.74 ms | 930.17 ms | 13.00 ms | **0.69 ms** / 9.10 ms | **308×** |
| `q7_decimal_settlement` | 2,380.18 ms | 432.27 ms | 1,197.54 ms | 8.00 ms | **0.52 ms** / 9.80 ms | **831×** |

### 1M Rows (`bolt.load_table`: 1.16s)

| Query | PG 18.7 (1T) | PG 18.7 (12T) | `pg_duckdb` | `HeavyDB` (Docker) | `pg_bolt` `CustomScan` / IPC | `pg_bolt` CS vs PG (12T) |
|---|---:|---:|---:|---:|---:|---:|
| `q1_article_region_net` | 146.86 ms | 53.08 ms | 91.72 ms | 17.00 ms | **0.57 ms** / 7.43 ms | **93.1×** |
| `q2_region_category_rev` | 227.15 ms | 74.07 ms | 105.91 ms | 20.00 ms | **1.62 ms** / 19.99 ms | **45.7×** |
| `q3_store_profit` | 228.32 ms | 72.66 ms | 126.48 ms | 17.00 ms | **0.79 ms** / 9.66 ms | **92.0×** |
| `q4_scalar_audit` | 148.01 ms | 49.05 ms | 113.09 ms | 13.00 ms | **0.53 ms** / 7.57 ms | **92.5×** |
| `q5_customer_ltv` | 305.28 ms | 308.48 ms | 186.38 ms | **11.00 ms** | 112.70 ms / 1,222.27 ms | **2.7×** |
| `q6_geo_distance_agg` | 110.66 ms | 42.09 ms | 105.19 ms | 14.00 ms | **0.56 ms** / 8.40 ms | **75.2×** |
| `q7_decimal_settlement` | 238.02 ms | 71.36 ms | 115.56 ms | 8.00 ms | **0.43 ms** / 7.58 ms | **166.0×** |

---

## 3. Criterion Suites in Containers (10M Rows)

### h2o.ai `GROUP BY` (`olap_benchmarks`, 10M rows)

| Query | PG 18.7 (1T) | PG 18.7 (12T) | `pg_duckdb` | `HeavyDB` (Docker) | `pg_bolt` `CustomScan` / IPC |
|---|---:|---:|---:|---:|---:|
| `q1_low_card_sum` | 1,702.51 ms | 319.26 ms | 749.04 ms | 11.00 ms | **0.65 ms** / 8.02 ms |
| `q2_med_card_2sum` | 1,980.05 ms | 372.92 ms | 707.90 ms | 82.00 ms | **3.26 ms** / 30.17 ms |
| `q3_two_key_sum` | 2,140.50 ms | 2,313.74 ms | 989.31 ms | 12.00 ms | **3.06 ms** / 29.00 ms |
| `q4_low_card_3avg` | 2,080.67 ms | 433.68 ms | 1,135.38 ms | 14.00 ms | **0.92 ms** / 9.16 ms |
| `q5_high_card_sum` | 3,107.66 ms | 3,609.90 ms | 1,479.01 ms | **10.00 ms** | 182.75 ms / 2,073.65 ms |

### Compute-Bound Expressions (`compute_benchmarks`, 10M rows)

| Query | PG 18.7 (1T) | PG 18.7 (12T) | `pg_duckdb` | `HeavyDB` (Docker) | `pg_bolt` `CustomScan` / IPC |
|---|---:|---:|---:|---:|---:|
| `c1_fma_sum` | 1,203.45 ms | 266.58 ms | 1,169.47 ms | 13.00 ms | **0.51 ms** / 9.57 ms |
| `c2_poly4_sum` | 1,457.31 ms | 326.88 ms | 1,035.96 ms | 14.00 ms | **0.54 ms** / 9.28 ms |
| `c3_sphere_filter_sum` | 1,119.08 ms | 260.12 ms | 1,172.78 ms | 12.00 ms | **0.48 ms** / 9.26 ms |
| `c4_weighted_sum` | 1,383.60 ms | 305.03 ms | 766.74 ms | 11.00 ms | **0.56 ms** / 9.65 ms |
| `c5_filtered_fma_sum` | 935.00 ms | 212.08 ms | 760.46 ms | 12.00 ms | **0.54 ms** / 9.48 ms |
| `c6_poly12_sum` | 2,091.86 ms | 449.22 ms | 631.17 ms | 18.00 ms | **0.79 ms** / 9.10 ms |

---

## 4. Underlying Engine (`craton-bolt` `0.15.0`) vs. `HeavyDB` on Local RTX 2060 (12 GB)

Unaggregated row-output suites run on an idle local **NVIDIA GeForce RTX 2060 (12,288 MiB VRAM)** comparing `craton-bolt` `0.15.0` (end-to-end Arrow `RecordBatch` output) against `HeavyDB` (`heavydb:cuda` Docker container, `heavysql -t -q`, reporting server `Execution time` and client `Total time` including Thrift row serialization).

### 50M-Row Arithmetic & Filtering (`query_benchmarks`)

| Query | `Craton Bolt` (E2E Arrow) | `HeavyDB` Exec (Server) | `HeavyDB` Total (incl. Thrift) |
|---|---:|---:|---:|
| `proj` (passthrough, 50M) | **177.52 ms** | 271.00 ms | 5,830.00 ms |
| `arith` (20-op chain, 50M) | **174.14 ms** | 465.00 ms | 5,419.00 ms |
| `filtered` (~12.5M rows) | **75.86 ms** | 328.00 ms | 1,661.00 ms |

### Scaling (`scaling_benchmarks` — `fused_filter_projection`, 1M / 10M / 100M)

| Scale | `Craton Bolt` (E2E Arrow) | `HeavyDB` Exec (Server) | `HeavyDB` Total (incl. Thrift) |
|---|---:|---:|---:|
| 1M rows (~750K out) | **3.90 ms** | 40.00 ms | 106.00 ms |
| 10M rows (~7.5M out) | **35.68 ms** | 138.00 ms | 877.00 ms |
| 100M rows (~75M out) | 543.97 ms | **361.00 ms** | 8,365.00 ms |
