# Heavy arithmetic (compute_benchmarks c1-c6) on the RTX 2060, PTX/CUDA backend

GeForce RTX 2060 (12 GB), 32-thread CPU, DuckDB 1.2 and Polars 0.42 (the `reference-benches` crates),
criterion medians, one engine per process, 10 samples, data resident on the GPU. Raw logs: `.claude/lc_*.log` (not committed).

| 100M rows | Bolt (GPU) | DuckDB CPU | Polars CPU | vs DuckDB | vs Polars |
|---|---:|---:|---:|---:|---:|
| c1 `SUM(a*b + c*d)` | 47.9 ms | 99.4 ms | 789 ms | 2.1x | 16x |
| c2 4th-degree polynomial | 39.4 ms | 48.3 ms | 1728 ms | 1.2x | 44x |
| c3 filter on a sum of squares | 80.0 ms | 106.6 ms | 1447 ms | 1.3x | 18x |
| c4 weighted sum | 45.7 ms | 111.8 ms | 2032 ms | 2.4x | 44x |
| c5 filtered `a*b` | 76.8 ms | 129.5 ms | 1219 ms | 1.7x | 16x |
| c6 12th-degree polynomial | 43.9 ms | 197.3 ms | 6940 ms | 4.5x | 158x |

| 200M rows | Bolt (GPU) | DuckDB CPU | Polars CPU | vs DuckDB | vs Polars |
|---|---:|---:|---:|---:|---:|
| c1 | 93.5 ms | 231.0 ms | 1853 ms | 2.5x | 20x |
| c2 | 80.0 ms | 97.7 ms | 3674 ms | 1.2x | 46x |
| c3 | 180.7 ms | 241.9 ms | 3171 ms | 1.3x | 18x |
| c4 | 93.6 ms | 236.7 ms | 4234 ms | 2.5x | 45x |
| c5 | 157.6 ms | 352.7 ms | 2667 ms | 2.2x | 17x |
| c6 | 79.6 ms | 483.8 ms | 9279 ms | 6.1x | 117x |
