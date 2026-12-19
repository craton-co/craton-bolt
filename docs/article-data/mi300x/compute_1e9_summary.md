## Benchmarks (criterion medians)

### compute_1e9

| Query | craton-bolt | duckdb | polars | Bolt vs best CPU |
|---|---:|---:|---:|---:|
| `c1_fma_sum` | 256 ms | 673 ms | 9.33 s | **2.63×** |
| `c2_poly4_sum` | 256 ms | 656 ms | 22 s | **2.57×** |
| `c3_sphere_filter_sum` | 544 ms | 1.01 s | 17.4 s | **1.85×** |
| `c4_weighted_sum` | 256 ms | 942 ms | 27.9 s | **3.68×** |
| `c5_filtered_fma_sum` | 512 ms | 957 ms | 14.2 s | **1.87×** |
| `c6_poly12_sum` | 256 ms | 2.53 s | 94 s | **9.88×** |

