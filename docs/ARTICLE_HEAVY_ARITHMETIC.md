<!--
applies-to: main
owner: maintainers
-->

# A billion rows of arithmetic in a quarter of a second, and you never pick the device

*Craton Bolt on an AMD Instinct MI300X, measured against DuckDB and Polars on the same machine. Every number is copied from `docs/article-data/mi300x/compute_1e9.json` (criterion medians) and the logs next to it.*

On a table of **1,000,000,000 rows**, the GPU summed an 11-operator arithmetic expression in **256 ms**.
DuckDB, using all 13 cores of the host, needed 656 ms to 2.5 s for the same kind of query.
Polars needed 9 to 94 seconds.

| query (1 billion rows, 4 `DOUBLE` columns) | Bolt on MI300X | DuckDB CPU | Polars CPU | vs DuckDB | vs Polars |
|---|---:|---:|---:|---:|---:|
| `SUM(a*b + c*d)` | **256 ms** | 673 ms | 9.32 s | 2.6x | 36x |
| `SUM(a*a*a*a - a*a*a + a*a)` | **256 ms** | 656 ms | 21.9 s | 2.6x | 86x |
| `SUM(a) WHERE a*a + b*b + c*c < 1.0` | **553 ms** | 1.01 s | 17.4 s | 1.8x | 31x |
| `SUM(a*0.4 + b*0.3 + c*0.2 + d*0.1)` | **257 ms** | 943 ms | 27.9 s | 3.7x | 108x |
| `SUM(a*b) WHERE c*c + d*d < 0.5` | **504 ms** | 962 ms | 14.2 s | 1.9x | 28x |
| `SUM` of a 12th-degree polynomial in `a` | **257 ms** | 2.52 s | 94.0 s | **9.8x** | **366x** |

The more arithmetic per row, the bigger the win: a GPU does the whole expression in one pass over the data while a CPU pays for every operator.

## The part that matters more: you don't choose where it runs

Look at the SQL above. There is no device name, no kernel, no "send this to the GPU" switch.
It is ordinary SQL, in a DuckDB session, with one extra step: load the extension.

```sql
LOAD 'bolt';
COPY measurements TO 'gpu_measurements' (FORMAT bolt);   -- once
SELECT * FROM bolt_query('SELECT SUM(a*b + c*d) FROM gpu_measurements');
```

The extension makes the placement decision for each query, not you:

- If a GPU is present and the query is one the engine can run correctly, it runs on the GPU. On an AMD Instinct card that is the same extension and the same SQL as on an NVIDIA card; only the build differs (`--features hip` instead of CUDA).
- If there is no GPU, or the extension's guard says a query could behave differently from DuckDB (decimal arithmetic, integer overflow rules, shapes it cannot prove safe), it runs on DuckDB's own engine on the CPU, with DuckDB's semantics.
- `bolt_execution_tier('<sql>')` tells you where a query would run, without running it. `bolt_explain` shows the plan. You only look at either when curious.

The same query text therefore works on a laptop with no GPU, on a workstation, and on a server with a 192 GB accelerator. What changes is the speed, not the code. The one thing you manage is whether the extension is installed.

## What was measured, and what it does not show

Be careful with these numbers:

- **These are engine-level measurements.** The benchmark (`benches/compute_benchmarks.rs`) drives the Bolt engine directly with the same SQL text. I did not measure these six queries through the DuckDB extension on the MI300X, so the table does not include the extension's own per-query overhead. The extension runs this same engine.
- **The table is already in GPU memory.** Loading 1B rows into the engine took 24 s once; each timing is a warm query on resident data, as in a GPU-resident warehouse. The CPU engines read the same data from RAM.
- **The correctness check is small.** The benchmark checks Bolt against DuckDB on a 100,000-row fixture before timing (all six match). I did not compare the 1B-row sums.
- **The CPU is modest.** The host's CPU is a 13-vCPU slice of a Xeon Platinum 8470. A 64-core CPU would narrow the gap.
- **The GPU is mostly idle.** Four of the queries land on 256 ms regardless of their shape. A profile at 100M rows showed the kernels themselves take about 1.3 ms per query; the rest is per-query overhead (a fresh device allocation, a synchronous copy back, host work). That means the results are conservative: this first AMD port is not tuned, and the speedups above should grow as that overhead is removed.
- **Not everything wins.** The same extension on the same card is slower than DuckDB on several other shapes (filtered group-bys, multi-aggregate `AVG`, scalar min/max). See `docs/ARTICLE_GPU_DUCKDB.md` for those results. Arithmetic-heavy scans are where the GPU's advantage is largest.

## Setup

- GPU: AMD Instinct MI300X (gfx942, 192 GB), ROCm 7.2.4.
- CPU baseline: Intel Xeon Platinum 8470, 13 vCPUs, 220 GB RAM, Linux 6.8.
- DuckDB 2.0.0, Polars 2.1.0, Craton Bolt 0.11.0 with the AMD backend (PTX translated to HIP C++).
- Data: 1,000,000,000 rows of four `DOUBLE` columns in [0, 1), generated identically for each engine; one engine per process.

## Reproduce

```bash
scripts/amd/push.sh user@HOST KEY compute     # COMPUTE_ROWS=1e9 by default
scripts/amd/fetch.sh HOST KEY latest
```

The raw criterion output and per-engine logs are in `docs/article-data/mi300x/`.
