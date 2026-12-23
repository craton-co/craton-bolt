# Craton Bolt Unified Benchmarks

Reproducible benchmark suite for `craton-bolt` and its extensions (`pg-bolt`, `duckdb-bolt`, `craton-spark`), covering:

- **Tier 1 — Star Schema Benchmark (SSB SF=10)**: 13 multi-table star-schema join queries (`60M` `lineorder` rows)
- **Tier 2 — ClickBench**: 43 wide-table analytical queries (`105` columns, `5M` / `100M` `hits` rows)
- **Tier 3 — Criterion Micro-Suite** (`benches/`): `h2o.ai` GROUP BY cardinality sweep, `Float64` JIT compute fusion, and `1M–100M` row-output scaling

## Benchmark Rules (Apples-to-Apples Policy)

1. **Engine vs. Engine (in-process, warm RAM/VRAM, zero network/Thrift overhead)**:
   - Compare **`craton-bolt`** directly against **`DuckDB`** (in-process), **`Polars`** (in-process CPU + optional GPU/cuDF), and **`HeavyDB`** (server-side execution time).
2. **Extension vs. Full Databases / Host Engines**:
   - **`pg_bolt`** vs. PostgreSQL (1T & 12T), `pg_duckdb`, HeavyDB
   - **`duckdb-bolt`** vs. DuckDB, HeavyDB
   - **`craton-spark`** vs. Apache Spark (vanilla Catalyst/Tungsten CPU), NVIDIA RAPIDS Accelerator for Apache Spark (`spark-rapids`), Apache DataFusion Comet, and HeavyDB / ClickHouse
3. **Idle Host & Oracle Verification**:
   - Run one contender active at a time on an idle host.
   - Verify results against exact DuckDB oracles (`--oracle`) on every run; report both passing query count and common-subset geometric mean.

## Quick Start (Docker GPU Runner)

```bash
# 1. Fetch ClickBench 5M Parquet + generate DuckDB oracles (cached in Docker volume)
docker compose -f benchmarks/docker/docker-compose.yml run --rm bench \
  bash /workspace/benchmarks/scripts/fetch_data.sh /data

# 2. Run craton-bolt on ClickBench 5M (verified against DuckDB oracle)
docker compose -f benchmarks/docker/docker-compose.yml run --rm bench \
  bolt_bench \
    --table hits=/data/clickbench/hits_5m.parquet \
    --queries /workspace/benchmarks/queries/clickbench.json \
    --oracle /data/clickbench/cb_5m_oracle.json \
    --iters 5

# 3. Run in-process DuckDB and Polars contenders on the exact same data & queries
docker compose -f benchmarks/docker/docker-compose.yml run --rm bench \
  python3 /workspace/benchmarks/scripts/bench_engines.py \
    --engine duckdb,polars \
    --table hits=/data/clickbench/hits_5m.parquet \
    --queries /workspace/benchmarks/queries/clickbench.json \
    --iters 5
```

## Quick Start (Native Host)

```bash
# Build the Rust benchmark runner
cargo build --manifest-path benchmarks/runner/Cargo.toml --release

# Run SSB SF=10 (after generating/placing Parquet tables in $DATA/ssb/sf10/)
./benchmarks/runner/target/release/bolt_bench \
  --table lineorder=$DATA/ssb/sf10/lineorder.parquet \
  --table date=$DATA/ssb/sf10/date.parquet \
  --table part=$DATA/ssb/sf10/part.parquet \
  --table supplier=$DATA/ssb/sf10/supplier.parquet \
  --table customer=$DATA/ssb/sf10/customer.parquet \
  --queries benchmarks/queries/ssb.json \
  --oracle $DATA/ssb/ssb_sf10_oracle.json \
  --iters 5

# Run Criterion GPU micro-suites
BOLT_BENCH_GPU=1 BOLT_SCALING_ROWS=1000000,10000000,100000000 \
  cargo bench --bench scaling_benchmarks -- --noplot
```
