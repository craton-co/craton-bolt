# `duckdb-bolt` Benchmarks (TCP-Bridged Contenders)

**Hardware & Software Environment (Idle Host):**
- **GPU:** NVIDIA RTX PRO 4500 Blackwell Server Edition (32 GB VRAM, Driver `595.99.02`, CUDA `12.4`)
- **CPU / RAM:** 16 vCPUs, 72 GiB RAM (+ 32 GB NVMe swapfile), Ubuntu 22.04
- **Versions:** `craton-bolt 0.16.2`, `DuckDB 2.0.0` (16T), `duckdb-bolt-extension 0.2.1`, `HeavyDB 6.1.1 CUDA` (baremetal & Docker `--gpus all` bridged port `6274`)
- **Methodology:** 1 cold warmup + 5 warm iterations per query (median reported); one contender active at a time.

> **Scope:** End-to-end extension & TCP client/server comparison (`duckdb-bolt 0.2.1`, `DuckDB 2.0.0` behind TCP loopback with Arrow IPC framing, and `HeavyDB 6.1.1` baremetal & Docker client `Total time` over Thrift/TCP; `pg_bolt` and `PostgreSQL` excluded).

---

## 1. Suite Geomeans (End-to-End, ms)

| Suite | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) |
|---|---:|---:|---:|---:|
| SSB SF=1 (6M, 13q) | **5.12 ms (13/13)** | 8.57 ms (13/13) | 13.26 ms (13/13) | 11.52 ms (13/13) |
| SSB SF=17 (102M, 13q) | **9.91 ms (13/13)** | 62.35 ms (13/13) | 19.12 ms (13/13) | 16.22 ms (13/13) |
| h2o 1M (11 agg queries) | **1.45 ms (11/11)** | 3.73 ms (11/11) | 16.02 ms (11/11) | 12.99 ms (11/11) |
| h2o 100M (11 agg queries) | **4.86 ms (11/11)** | 57.16 ms (11/11) | 26.26 ms (11/11) | 25.45 ms (11/11) |
| ClickBench 1M (43q) | 15.64 ms (43/43) | **4.42 ms (43/43)** | 9.35 ms (34/43) | 8.54 ms (34/43) |

---

## 2. Unified h2o Suite — 100M Rows (11 Aggregate Queries, Median ms)

| Query | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) |
|---|---:|---:|---:|---:|
| `c1_fma_sum` | **5.41 ms** | 52.22 ms | 14.00 ms | 13.00 ms |
| `c2_poly4_sum` | **2.71 ms** | 23.40 ms | 12.00 ms | 11.00 ms |
| `c3_sphere_filter_sum` | **4.38 ms** | 43.96 ms | 14.00 ms | 14.00 ms |
| `c4_weighted_sum` | **5.50 ms** | 55.20 ms | 15.00 ms | 14.00 ms |
| `c5_filtered_fma_sum` | **5.66 ms** | 54.74 ms | 15.00 ms | 15.00 ms |
| `c6_poly12_sum` | **6.19 ms** | 41.28 ms | 22.00 ms | 25.00 ms |
| `q1_low_card_sum` | **1.58 ms** | 28.87 ms | 11.00 ms | 11.00 ms |
| `q2_med_card_2sum` | **6.27 ms** | 49.37 ms | 42.00 ms | 33.00 ms |
| `q3_two_key_sum` | **5.58 ms** | 162.32 ms | 71.00 ms | 76.00 ms |
| `q4_low_card_3avg` | **5.99 ms** | 47.64 ms | 72.00 ms | 69.00 ms |
| `q5_high_card_sum` | **8.73 ms** | 288.32 ms | 149.00 ms | 145.00 ms |

---

## 3. Unified h2o Suite — 1M Rows (11 Aggregate Queries, Median ms)

| Query | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) |
|---|---:|---:|---:|---:|
| `c1_fma_sum` | **1.36 ms** | 2.60 ms | 8.00 ms | 4.00 ms |
| `c2_poly4_sum` | **1.11 ms** | 1.58 ms | 6.00 ms | 5.00 ms |
| `c3_sphere_filter_sum` | **1.40 ms** | 2.23 ms | 8.00 ms | 5.00 ms |
| `c4_weighted_sum` | **1.14 ms** | 2.54 ms | 6.00 ms | 5.00 ms |
| `c5_filtered_fma_sum` | **1.11 ms** | 2.62 ms | 7.00 ms | 4.00 ms |
| `c6_poly12_sum` | **1.67 ms** | 2.85 ms | 13.00 ms | 10.00 ms |
| `q1_low_card_sum` | **1.03 ms** | 1.57 ms | 8.00 ms | 8.00 ms |
| `q2_med_card_2sum` | **1.18 ms** | 4.11 ms | 35.00 ms | 33.00 ms |
| `q3_two_key_sum` | **2.17 ms** | 20.08 ms | 63.00 ms | 64.00 ms |
| `q4_low_card_3avg` | **1.27 ms** | 2.63 ms | 46.00 ms | 48.00 ms |
| `q5_high_card_sum` | **4.01 ms** | 33.18 ms | 105.00 ms | 110.00 ms |

---

## 4. Star Schema Benchmark — SSB SF=17 (102M Rows, Median ms)

| Query | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) |
|---|---:|---:|---:|---:|
| `Q1.1` | **3.07 ms** | 51.46 ms | 14.00 ms | 12.00 ms |
| `Q1.2` | **2.53 ms** | 45.55 ms | 14.00 ms | 13.00 ms |
| `Q1.3` | **2.73 ms** | 39.76 ms | 13.00 ms | 12.00 ms |
| `Q2.1` | **13.59 ms** | 68.00 ms | 21.00 ms | 15.00 ms |
| `Q2.2` | **13.20 ms** | 62.32 ms | 17.00 ms | 15.00 ms |
| `Q2.3` | **10.49 ms** | 42.67 ms | 15.00 ms | 14.00 ms |
| `Q3.1` | **12.11 ms** | 91.09 ms | 19.00 ms | 14.00 ms |
| `Q3.2` | **11.15 ms** | 67.97 ms | 26.00 ms | 20.00 ms |
| `Q3.3` | **7.97 ms** | 53.28 ms | 26.00 ms | 20.00 ms |
| `Q3.4` | **7.65 ms** | 56.02 ms | 23.00 ms | 19.00 ms |
| `Q4.1` | 28.67 ms | 99.72 ms | 19.00 ms | **18.00 ms** |
| `Q4.2` | 34.15 ms | 90.75 ms | 23.00 ms | **19.00 ms** |
| `Q4.3` | 27.50 ms | 76.40 ms | 26.00 ms | **25.00 ms** |

---

## 5. Star Schema Benchmark — SSB SF=1 (6M Rows, Median ms)

| Query | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) |
|---|---:|---:|---:|---:|
| `Q1.1` | **1.92 ms** | 6.80 ms | 18.00 ms | 13.00 ms |
| `Q1.2` | **2.51 ms** | 4.70 ms | 13.00 ms | 11.00 ms |
| `Q1.3` | **1.83 ms** | 4.63 ms | 13.00 ms | 9.00 ms |
| `Q2.1` | **4.96 ms** | 9.69 ms | 15.00 ms | 13.00 ms |
| `Q2.2` | **4.34 ms** | 9.20 ms | 12.00 ms | 10.00 ms |
| `Q2.3` | **4.24 ms** | 9.03 ms | 10.00 ms | 10.00 ms |
| `Q3.1` | 13.57 ms | 11.43 ms | 14.00 ms | **10.00 ms** |
| `Q3.2` | **2.64 ms** | 9.81 ms | 17.00 ms | 16.00 ms |
| `Q3.3` | **2.95 ms** | 8.05 ms | 16.00 ms | 17.00 ms |
| `Q3.4` | **3.32 ms** | 6.76 ms | 16.00 ms | 16.00 ms |
| `Q4.1` | 17.54 ms | 12.54 ms | 10.00 ms | **8.00 ms** |
| `Q4.2` | 20.18 ms | 13.47 ms | **9.00 ms** | 9.00 ms |
| `Q4.3` | 16.65 ms | **10.99 ms** | 13.00 ms | 12.00 ms |
