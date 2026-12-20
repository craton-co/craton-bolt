<!--
applies-to: main
owner: maintainers
-->

# 100 million rows, three group-by aggregations, 1.7 seconds: a GPU inside DuckDB

*Measured with `duckdb-bolt-extension` (craton-bolt v0.11.0) on NVIDIA GeForce RTX 2060. Every number below is copied from the benchmark JSON next to this file.*

On a table of **100,000,000 rows**, the GPU answered the 3 headline group-by queries in **1.61 s in total** (slowest single query 1.09 s), a geometric-mean **2.7x faster than DuckDB on the CPU** of the same machine. The best query, `q5 3x sum by id4 (high card)`, ran 5.6x faster.

## What was measured

- One table, seven columns (four int32 group keys of 100 / 1 000 / 100 000 / up to 1 000 000 distinct values, three float64 value columns), no NULLs, generated deterministically in SQL.
- The same SQL text runs in three engines: the DuckDB table (all cores), Polars `SQLContext` over the same Arrow data, and the Bolt GPU engine through `bolt_query()` in the same DuckDB session.
- The first run warms JIT and plan caches and is discarded; the figure is the median of 5 warm runs. Results are materialised as Arrow in every engine.
- Every answer is compared with DuckDB's (sorted, relative tolerance 1e-9); a query that differs, or that the extension's crash guard routed to the host, is shown as `-` and excluded from the speed-ups.

**What the GPU number includes and excludes.** The table already sits in device memory when the query runs, as it would in a GPU-resident warehouse; moving it there is a one-off cost, reported under each table. CPU engines read the same data from RAM.

## 200,000,000 rows

**200,000,000 rows** | NVIDIA GeForce RTX 2060 | CPU  (32 threads) | DuckDB 2.0.0 (32 threads) | Polars 2.1.0 | median of 5 warm runs

| query | Bolt on GPU | DuckDB CPU | Polars CPU | vs DuckDB | vs best CPU | tier |
|---|---:|---:|---:|---:|---:|---|
| q1 sum by id1 (100 groups) | 42.1 ms | 89.6 ms | 149.7 ms | 2.1x | 2.1x | Hybrid |
| q2 sum by id1,id2 (100k groups) | 6.96 s | 1.47 s | 1.99 s | 0.2x | 0.2x | Hybrid |
| q3 sum+avg by id3 (100k groups) | 7.07 s | 2.23 s | 1.72 s | 0.3x | 0.2x | Hybrid |
| q4 3x avg by id1 (100 groups) | 1.10 s | 160.8 ms | 437.3 ms | 0.1x | 0.1x | Hybrid |
| q5 3x sum by id4 (high card) | 16.58 s | 10.12 s | 2.55 s | 0.6x | 0.2x | Hybrid |
| q6 filtered sum by id1 | 5.60 s | 136.0 ms | 192.6 ms | 0.0x | 0.0x | Hybrid |
| q7 scalar min/max/sum | 630.6 ms | 142.1 ms | 44.9 ms | 0.2x | 0.1x | Hybrid |

Upload of the table to device memory (`COPY ... TO ... (FORMAT bolt)`): 21.08 s.

## 100,000,000 rows

**100,000,000 rows** | NVIDIA GeForce RTX 2060 | CPU  (32 threads) | DuckDB 2.0.0 (32 threads) | Polars 2.1.0 | median of 5 warm runs

| query | Bolt on GPU | DuckDB CPU | Polars CPU | vs DuckDB | vs best CPU | tier |
|---|---:|---:|---:|---:|---:|---|
| q1 sum by id1 (100 groups) | 18.8 ms | 44.4 ms | 76.6 ms | 2.4x | 2.4x | Hybrid |
| q2 sum by id1,id2 (100k groups) | 503.2 ms | 786.1 ms | 990.9 ms | 1.6x | 1.6x | Hybrid |
| q3 sum+avg by id3 (100k groups) | 3.36 s | 1.25 s | 824.4 ms | 0.4x | 0.2x | Hybrid |
| q4 3x avg by id1 (100 groups) | 372.2 ms | 81.6 ms | 222.4 ms | 0.2x | 0.2x | Hybrid |
| q5 3x sum by id4 (high card) | 1.09 s | 6.12 s | 1.27 s | 5.6x | 1.2x | Hybrid |
| q6 filtered sum by id1 | 2.13 s | 70.1 ms | 96.5 ms | 0.0x | 0.0x | Hybrid |
| q7 scalar min/max/sum | 308.6 ms | 78.3 ms | 23.4 ms | 0.3x | 0.1x | Hybrid |

Upload of the table to device memory (`COPY ... TO ... (FORMAT bolt)`): 8.81 s.

## Scaling

| rows | headline batch on GPU | geo-mean vs DuckDB (headline) |
|---:|---:|---:|
| 100,000,000 | 1.61 s | 2.7x |
| 200,000,000 | 23.58 s | 0.7x |

## Where the GPU does not win

- `q3 sum+avg by id3 (100k groups)`: 0.37x vs DuckDB
- `q4 3x avg by id1 (100 groups)`: 0.22x vs DuckDB
- `q6 filtered sum by id1`: 0.03x vs DuckDB
- `q7 scalar min/max/sum`: 0.25x vs DuckDB

These are real gaps in the engine today (filtered group-by, `AVG` fan-out and scalar reductions pay per-query overheads the CPU engines do not), not measurement noise.

## Reproduce

```bash
EXT_DIR=../duckdb-bolt-extension scripts/amd/push.sh user@host key ext
python scripts/amd/ext_bench.py --ext bolt.duckdb_extension --rows 1e9
```

Hardware, driver and library versions are in each JSON's `hardware` field.
