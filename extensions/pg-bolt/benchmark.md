# `pg_bolt` Benchmarks (TCP-Bridged & Extension Contenders)

**Hardware & Software Environment (Idle Host):**
- **GPU:** NVIDIA RTX PRO 4500 Blackwell Server Edition (32 GB VRAM, Driver `595.99.02`, CUDA `12.4`)
- **CPU / RAM:** 16 vCPUs, 72 GiB RAM (+ 32 GB NVMe swapfile), Ubuntu 22.04
- **Versions:** `craton-bolt 0.16.2`, `DuckDB 2.0.0` (16T), `duckdb-bolt-extension 0.2.1`, `pg_bolt 0.3.3`, `PostgreSQL 18.7` (16T, `UNLOGGED`), `HeavyDB 6.1.1 CUDA` (baremetal & Docker `--gpus all` bridged port `6274`)
- **Methodology:** 1 cold warmup + 5 warm iterations per query (median reported); one contender active at a time.

> **Scope:** End-to-end client/server & extension comparison (`pg_bolt 0.3.3`, `duckdb-bolt 0.2.1`, `DuckDB 2.0.0` behind TCP loopback with Arrow IPC framing, `HeavyDB 6.1.1` baremetal & Docker client `Total time` over Thrift/TCP, and `PostgreSQL 18.7` 16T). All prior L40S / RTX 2060 results have been replaced.

---

## 1. Suite Geomeans (End-to-End, ms)

| Suite | pg_bolt 0.3.3 | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) | PostgreSQL 18.7 (16T) |
|---|---:|---:|---:|---:|---:|---:|
| SSB SF=1 (6M, 13q) | **3.31 ms (13/13)** | 5.12 ms (13/13) | 8.57 ms (13/13) | 13.26 ms (13/13) | 11.52 ms (13/13) | 136.28 ms (13/13) |
| SSB SF=17 (102M, 13q) | 13,206.81 ms (13/13) | **9.91 ms (13/13)** | 62.35 ms (13/13) | 19.12 ms (13/13) | 16.22 ms (13/13) | 1,433.13 ms (13/13) |
| h2o 1M (11 agg queries) | **1.19 ms (11/11)** | 1.45 ms (11/11) | 3.73 ms (11/11) | 16.02 ms (11/11) | 12.99 ms (11/11) | 51.48 ms (11/11) |
| h2o 100M (11 agg queries) | 8.86 ms (11/11) | **4.86 ms (11/11)** | 57.16 ms (11/11) | 26.26 ms (11/11) | 25.45 ms (11/11) | 1,394.72 ms (11/11) |
| ClickBench 1M (43q) | **3.41 ms (33/43)** | 15.64 ms (43/43) | 4.42 ms (43/43) | 9.35 ms (34/43) | 8.54 ms (34/43) | 168.51 ms (43/43) |

---

## 2. Unified h2o Suite — 100M Rows (11 Aggregate Queries, Median ms)

| Query | pg_bolt 0.3.3 | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) | PostgreSQL 18.7 (16T) |
|---|---:|---:|---:|---:|---:|---:|
| `c1_fma_sum` | **4.41 ms** | 5.41 ms | 52.22 ms | 14.00 ms | 13.00 ms | 771.85 ms |
| `c2_poly4_sum` | **1.69 ms** | 2.71 ms | 23.40 ms | 12.00 ms | 11.00 ms | 854.74 ms |
| `c3_sphere_filter_sum` | **3.36 ms** | 4.38 ms | 43.96 ms | 14.00 ms | 14.00 ms | 902.69 ms |
| `c4_weighted_sum` | **4.45 ms** | 5.50 ms | 55.20 ms | 15.00 ms | 14.00 ms | 802.78 ms |
| `c5_filtered_fma_sum` | **4.41 ms** | 5.66 ms | 54.74 ms | 15.00 ms | 15.00 ms | 821.48 ms |
| `c6_poly12_sum` | **4.31 ms** | 6.19 ms | 41.28 ms | 22.00 ms | 25.00 ms | 1,499.10 ms |
| `q1_low_card_sum` | **0.588 ms** | 1.58 ms | 28.87 ms | 11.00 ms | 11.00 ms | 1,265.48 ms |
| `q2_med_card_2sum` | 15.10 ms | **6.27 ms** | 49.37 ms | 42.00 ms | 33.00 ms | 1,502.99 ms |
| `q3_two_key_sum` | 262.60 ms | **5.58 ms** | 162.32 ms | 71.00 ms | 76.00 ms | 3,647.29 ms |
| `q4_low_card_3avg` | **4.65 ms** | 5.99 ms | 47.64 ms | 72.00 ms | 69.00 ms | 1,667.68 ms |
| `q5_high_card_sum` | 1,143.88 ms | **8.73 ms** | 288.32 ms | 149.00 ms | 145.00 ms | 5,703.41 ms |

---

## 3. Unified h2o Suite — 1M Rows (11 Aggregate Queries, Median ms)

| Query | pg_bolt 0.3.3 | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) | PostgreSQL 18.7 (16T) |
|---|---:|---:|---:|---:|---:|---:|
| `c1_fma_sum` | **0.132 ms** | 1.36 ms | 2.60 ms | 8.00 ms | 4.00 ms | 28.69 ms |
| `c2_poly4_sum` | **0.186 ms** | 1.11 ms | 1.58 ms | 6.00 ms | 5.00 ms | 33.57 ms |
| `c3_sphere_filter_sum` | **0.147 ms** | 1.40 ms | 2.23 ms | 8.00 ms | 5.00 ms | 32.45 ms |
| `c4_weighted_sum` | **0.142 ms** | 1.14 ms | 2.54 ms | 6.00 ms | 5.00 ms | 31.78 ms |
| `c5_filtered_fma_sum` | **0.145 ms** | 1.11 ms | 2.62 ms | 7.00 ms | 4.00 ms | 33.61 ms |
| `c6_poly12_sum` | **0.235 ms** | 1.67 ms | 2.85 ms | 13.00 ms | 10.00 ms | 43.21 ms |
| `q1_low_card_sum` | **0.231 ms** | 1.03 ms | 1.57 ms | 8.00 ms | 8.00 ms | 38.37 ms |
| `q2_med_card_2sum` | 12.63 ms | **1.18 ms** | 4.11 ms | 35.00 ms | 33.00 ms | 41.36 ms |
| `q3_two_key_sum` | 337.16 ms | **2.17 ms** | 20.08 ms | 63.00 ms | 64.00 ms | 160.43 ms |
| `q4_low_card_3avg` | **0.467 ms** | 1.27 ms | 2.63 ms | 46.00 ms | 48.00 ms | 45.46 ms |
| `q5_high_card_sum` | 871.94 ms | **4.01 ms** | 33.18 ms | 105.00 ms | 110.00 ms | 402.93 ms |

---

## 4. Star Schema Benchmark — SSB SF=17 (102M Rows, Median ms)

| Query | pg_bolt 0.3.3 | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) | PostgreSQL 18.7 (16T) |
|---|---:|---:|---:|---:|---:|---:|
| `Q1.1` | 7,110.67 ms | **3.07 ms** | 51.46 ms | 14.00 ms | 12.00 ms | 973.75 ms |
| `Q1.2` | 7,896.99 ms | **2.53 ms** | 45.55 ms | 14.00 ms | 13.00 ms | 1,038.85 ms |
| `Q1.3` | 7,857.63 ms | **2.73 ms** | 39.76 ms | 13.00 ms | 12.00 ms | 1,098.64 ms |
| `Q2.1` | 22,783.36 ms | **13.59 ms** | 68.00 ms | 21.00 ms | 15.00 ms | 1,512.12 ms |
| `Q2.2` | 20,487.40 ms | **13.20 ms** | 62.32 ms | 17.00 ms | 15.00 ms | 1,334.84 ms |
| `Q2.3` | 19,188.11 ms | **10.49 ms** | 42.67 ms | 15.00 ms | 14.00 ms | 1,354.78 ms |
| `Q3.1` | 33,100.57 ms | **12.11 ms** | 91.09 ms | 19.00 ms | 14.00 ms | 1,905.96 ms |
| `Q3.2` | 20,638.50 ms | **11.15 ms** | 67.97 ms | 26.00 ms | 20.00 ms | 1,313.32 ms |
| `Q3.3` | 19,147.23 ms | **7.97 ms** | 53.28 ms | 26.00 ms | 20.00 ms | 1,187.02 ms |
| `Q3.4` | 1,628.62 ms | **7.65 ms** | 56.02 ms | 23.00 ms | 19.00 ms | 1,140.98 ms |
| `Q4.1` | 46,611.54 ms | 28.67 ms | 99.72 ms | 19.00 ms | **18.00 ms** | 1,964.54 ms |
| `Q4.2` | 13,849.88 ms | 34.15 ms | 90.75 ms | 23.00 ms | **19.00 ms** | 1,834.39 ms |
| `Q4.3` | 6,842.16 ms | 27.50 ms | 76.40 ms | 26.00 ms | **25.00 ms** | 2,897.37 ms |

---

## 5. Star Schema Benchmark — SSB SF=1 (6M Rows, Median ms)

| Query | pg_bolt 0.3.3 | duckdb-bolt 0.2.1 | DuckDB 2.0 (TCP) | HeavyDB Baremetal (Total) | HeavyDB Docker (Total) | PostgreSQL 18.7 (16T) |
|---|---:|---:|---:|---:|---:|---:|
| `Q1.1` | **0.159 ms** | 1.92 ms | 6.80 ms | 18.00 ms | 13.00 ms | 111.64 ms |
| `Q1.2` | **0.187 ms** | 2.51 ms | 4.70 ms | 13.00 ms | 11.00 ms | 114.13 ms |
| `Q1.3` | **0.188 ms** | 1.83 ms | 4.63 ms | 13.00 ms | 9.00 ms | 119.72 ms |
| `Q2.1` | **2.22 ms** | 4.96 ms | 9.69 ms | 15.00 ms | 13.00 ms | 138.94 ms |
| `Q2.2` | 10.46 ms | **4.34 ms** | 9.20 ms | 12.00 ms | 10.00 ms | 134.10 ms |
| `Q2.3` | **1.47 ms** | 4.24 ms | 9.03 ms | 10.00 ms | 10.00 ms | 115.69 ms |
| `Q3.1` | **9.71 ms** | 13.57 ms | 11.43 ms | 14.00 ms | 10.00 ms | 139.70 ms |
| `Q3.2` | 10.34 ms | **2.64 ms** | 9.81 ms | 17.00 ms | 16.00 ms | 119.95 ms |
| `Q3.3` | 10.09 ms | **2.95 ms** | 8.05 ms | 16.00 ms | 17.00 ms | 102.96 ms |
| `Q3.4` | 10.24 ms | **3.32 ms** | 6.76 ms | 16.00 ms | 16.00 ms | 119.13 ms |
| `Q4.1` | 14.65 ms | 17.54 ms | 12.54 ms | 10.00 ms | **8.00 ms** | 170.01 ms |
| `Q4.2` | 15.51 ms | 20.18 ms | 13.47 ms | **9.00 ms** | 9.00 ms | 358.99 ms |
| `Q4.3` | 12.89 ms | 16.65 ms | **10.99 ms** | 13.00 ms | 12.00 ms | 135.58 ms |
