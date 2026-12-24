# Craton Bolt Benchmarks (Engines)

**Hardware & Software Environment (Idle Host):**
- **GPU:** NVIDIA RTX PRO 4500 Blackwell Server Edition (32 GB VRAM, Driver `595.99.02`, CUDA `12.4`)
- **CPU / RAM:** 16 vCPUs, 72 GiB RAM (+ 32 GB NVMe swapfile), Ubuntu 22.04
- **Versions:** `craton-bolt 0.16.2`, `DuckDB 2.0.0` (16T), `duckdb-bolt-extension 0.2.1`, `pg_bolt 0.3.3`, `PostgreSQL 18.7` (16T, `UNLOGGED`), `HeavyDB 6.1.1 CUDA` (baremetal & Docker `--gpus all` bridged port `6274`)
- **Methodology:** 1 cold warmup + 5 warm iterations per query (median reported); one contender active at a time.

> **Scope:** Engine-vs-engine warm execution comparison (`craton-bolt` GPU in-process, `DuckDB 2.0.0` 16T in-process, `HeavyDB 6.1.1` baremetal & Docker server-side `Execution time`). All prior L40S / RTX 2060 results have been replaced with this unified Blackwell PRO 4500 run.

---

## 1. Suite Geomeans (Warm Execution, ms)

| Suite | Craton Bolt (GPU) | DuckDB 2.0.0 (16T) | HeavyDB Baremetal (Exec) | HeavyDB Docker (Exec) |
|---|---:|---:|---:|---:|
| SSB SF=1 (6M, 13q) | **1.13 ms (13/13)** | 8.51 ms (13/13) | 12.24 ms (13/13) | 10.65 ms (13/13) |
| SSB SF=17 (102M, 13q) | **7.27 ms (13/13)** | 52.84 ms (13/13) | 18.10 ms (13/13) | 15.20 ms (13/13) |
| h2o 1M (11 agg queries) | **0.086 ms (11/11)** | 2.38 ms (11/11) | 9.54 ms (11/11) | 7.24 ms (11/11) |
| h2o 1M (all 15 queries) | **0.103 ms (15/15)** | 2.10 ms (15/15) | 9.44 ms (15/15) | 7.76 ms (15/15) |
| h2o 100M (11 agg queries) | **2.76 ms (11/11)** | 55.94 ms (11/11) | 17.32 ms (11/11) | 16.94 ms (11/11) |
| h2o 100M (all 15 queries) | **3.63 ms (15/15)** | 58.68 ms (15/15) | — (11/15) | — (11/15) |
| ClickBench 1M (43q) | **1.18 ms (33/43)** | 4.21 ms (43/43) | 8.20 ms (34/43) | 7.57 ms (34/43) |

---

## 2. Unified h2o Suite — 100M Rows (Median Execution, ms)

| Query | Craton Bolt (GPU) | DuckDB 2.0.0 (16T) | HeavyDB Baremetal (Exec) | HeavyDB Docker (Exec) |
|---|---:|---:|---:|---:|
| `c1_fma_sum` | **4.17 ms** | 48.79 ms | 14.00 ms | 13.00 ms |
| `c2_poly4_sum` | **1.51 ms** | 20.81 ms | 11.00 ms | 10.00 ms |
| `c3_sphere_filter_sum` | **3.21 ms** | 44.96 ms | 13.00 ms | 13.00 ms |
| `c4_weighted_sum` | **4.23 ms** | 52.55 ms | 14.00 ms | 13.00 ms |
| `c5_filtered_fma_sum` | **4.25 ms** | 54.46 ms | 14.00 ms | 14.00 ms |
| `c6_poly12_sum` | **4.12 ms** | 41.18 ms | 21.00 ms | 24.00 ms |
| `q1_low_card_sum` | **0.335 ms** | 30.96 ms | 11.00 ms | 10.00 ms |
| `q2_med_card_2sum` | **4.49 ms** | 53.25 ms | 39.00 ms | 30.00 ms |
| `q3_two_key_sum` | **2.61 ms** | 150.27 ms | 14.00 ms | 18.00 ms |
| `q4_low_card_3avg` | **4.30 ms** | 49.85 ms | 71.00 ms | 69.00 ms |
| `q5_high_card_sum` | **2.83 ms** | 252.94 ms | 12.00 ms | 12.00 ms |
| `proj` | **0.001 ms** | 67.05 ms | skipped | skipped |
| `arith` | 335.06 ms | **96.64 ms** | skipped | skipped |
| `filtered` | 117.36 ms | **42.23 ms** | skipped | skipped |
| `fused_filter_projection` | 174.49 ms | **73.29 ms** | skipped | skipped |

---

## 3. Unified h2o Suite — 1M Rows (Median Execution, ms)

| Query | Craton Bolt (GPU) | DuckDB 2.0.0 (16T) | HeavyDB Baremetal (Exec) | HeavyDB Docker (Exec) |
|---|---:|---:|---:|---:|
| `c1_fma_sum` | **0.048 ms** | 1.85 ms | 7.00 ms | 3.00 ms |
| `c2_poly4_sum` | **0.048 ms** | 1.39 ms | 5.00 ms | 4.00 ms |
| `c3_sphere_filter_sum` | **0.054 ms** | 1.71 ms | 7.00 ms | 4.00 ms |
| `c4_weighted_sum` | **0.054 ms** | 1.97 ms | 5.00 ms | 4.00 ms |
| `c5_filtered_fma_sum` | **0.053 ms** | 1.93 ms | 7.00 ms | 3.00 ms |
| `c6_poly12_sum` | **0.086 ms** | 2.37 ms | 12.00 ms | 9.00 ms |
| `q1_low_card_sum` | **0.061 ms** | 1.35 ms | 7.00 ms | 7.00 ms |
| `q2_med_card_2sum` | **0.130 ms** | 2.90 ms | 33.00 ms | 30.00 ms |
| `q3_two_key_sum` | **0.225 ms** | 6.65 ms | 8.00 ms | 8.00 ms |
| `q4_low_card_3avg` | **0.124 ms** | 1.91 ms | 45.00 ms | 47.00 ms |
| `q5_high_card_sum` | **0.302 ms** | 7.21 ms | 7.00 ms | 7.00 ms |
| `proj` | **0.001 ms** | 0.979 ms | 8.00 ms | 9.00 ms |
| `arith` | 2.78 ms | **2.20 ms** | 11.00 ms | 12.00 ms |
| `filtered` | **0.589 ms** | 1.42 ms | 8.00 ms | 8.00 ms |
| `fused_filter_projection` | **0.866 ms** | 1.59 ms | 10.00 ms | 9.00 ms |

---

## 4. Star Schema Benchmark — SSB SF=17 (102M Rows, Median Execution, ms)

| Query | Craton Bolt (GPU) | DuckDB 2.0.0 (16T) | HeavyDB Baremetal (Exec) | HeavyDB Docker (Exec) |
|---|---:|---:|---:|---:|
| `Q1.1` | **1.31 ms** | 47.11 ms | 13.00 ms | 11.00 ms |
| `Q1.2` | **0.993 ms** | 41.64 ms | 13.00 ms | 12.00 ms |
| `Q1.3` | **0.973 ms** | 35.72 ms | 12.00 ms | 11.00 ms |
| `Q2.1` | **8.09 ms** | 56.00 ms | 20.00 ms | 14.00 ms |
| `Q2.2` | **7.57 ms** | 54.71 ms | 16.00 ms | 15.00 ms |
| `Q2.3` | **6.38 ms** | 34.65 ms | 14.00 ms | 13.00 ms |
| `Q3.1` | **7.14 ms** | 79.69 ms | 18.00 ms | 13.00 ms |
| `Q3.2` | **13.07 ms** | 57.77 ms | 25.00 ms | 18.00 ms |
| `Q3.3` | **12.74 ms** | 46.81 ms | 25.00 ms | 20.00 ms |
| `Q3.4` | **12.47 ms** | 40.01 ms | 22.00 ms | 18.00 ms |
| `Q4.1` | 31.52 ms | 76.95 ms | 19.00 ms | **16.00 ms** |
| `Q4.2` | 35.40 ms | 78.78 ms | 21.00 ms | **18.00 ms** |
| `Q4.3` | **19.39 ms** | 64.44 ms | 25.00 ms | 24.00 ms |

---

## 5. Star Schema Benchmark — SSB SF=1 (6M Rows, Median Execution, ms)

| Query | Craton Bolt (GPU) | DuckDB 2.0.0 (16T) | HeavyDB Baremetal (Exec) | HeavyDB Docker (Exec) |
|---|---:|---:|---:|---:|
| `Q1.1` | **0.087 ms** | 6.31 ms | 17.00 ms | 12.00 ms |
| `Q1.2` | **0.075 ms** | 4.53 ms | 11.00 ms | 10.00 ms |
| `Q1.3` | **0.083 ms** | 4.31 ms | 12.00 ms | 8.00 ms |
| `Q2.1` | **1.59 ms** | 9.06 ms | 14.00 ms | 12.00 ms |
| `Q2.2` | **1.77 ms** | 9.58 ms | 12.00 ms | 9.00 ms |
| `Q2.3` | **1.34 ms** | 8.15 ms | 9.00 ms | 9.00 ms |
| `Q3.1` | **0.533 ms** | 12.02 ms | 14.00 ms | 9.00 ms |
| `Q3.2` | **0.630 ms** | 9.83 ms | 16.00 ms | 15.00 ms |
| `Q3.3` | **0.371 ms** | 7.98 ms | 15.00 ms | 17.00 ms |
| `Q3.4` | 8.98 ms | **7.34 ms** | 14.00 ms | 15.00 ms |
| `Q4.1` | 13.76 ms | 12.82 ms | **8.00 ms** | 8.00 ms |
| `Q4.2` | 15.35 ms | 13.85 ms | 9.00 ms | **8.00 ms** |
| `Q4.3` | **10.57 ms** | 11.51 ms | 12.00 ms | 11.00 ms |

---

## 6. Criterion `olap_benchmarks` (`craton-bolt` GPU)

| Query | 1M Rows | 100M Rows |
|---|---:|---:|
| `q1_low_card_sum` (100 groups) | **0.052 ms** (52.47 µs) | **0.341 ms** (340.57 µs) |
| `q2_med_card_2sum` (10K groups) | **0.240 ms** (239.56 µs) | **5.32 ms** |
| `q3_two_key_sum` (1M groups) | **1.65 ms** | **4.32 ms** |
| `q4_low_card_3avg` (100 groups) | **0.117 ms** (116.63 µs) | **4.34 ms** |
| `q5_high_card_sum` (1M groups) | **5.69 ms** | **11.76 ms** |
