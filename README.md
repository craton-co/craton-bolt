# Craton Bolt

[![crates.io](https://img.shields.io/crates/v/craton-bolt.svg)](https://crates.io/crates/craton-bolt) [![docs.rs](https://docs.rs/craton-bolt/badge.svg)](https://docs.rs/craton-bolt) [![CI](https://github.com/craton-co/craton-bolt/actions/workflows/ci.yml/badge.svg)](https://github.com/craton-co/craton-bolt/actions/workflows/ci.yml) [![License: AGPL-3.0-only](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](LICENSE) [![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](Cargo.toml)

> JIT-compiled GPU SQL engine. SQL strings go in, PTX comes out at runtime, the GPU does the rest — on NVIDIA through the CUDA driver, on AMD through a PTX → HIP C++ translation compiled by hiprtc.

Craton Bolt is a SQL execution engine written in Rust that compiles each query into a fresh NVIDIA PTX kernel at runtime, loads it via the CUDA driver, and runs it on the GPU. There is no C++ shim, no precompiled kernel library, and no FFI to a third-party query engine. The full pipeline — parse → plan → codegen → launch — is pure Rust on top of the raw CUDA driver API.

The project's two distinguishing ideas:

1. **Kernel fusion via runtime PTX.** Most GPU dataframe engines (RAPIDS / cuDF) chain precompiled kernels and bounce intermediates through global memory. Craton Bolt emits a single PTX kernel per query, keeping the entire fused expression tree in registers. Comparable in spirit to what Polars / DataFusion do for the CPU via codegen and Arrow-native vectorisation, but targeting the GPU.
2. **Borrow-checked GPU memory ("CUDA-Oxide").** GPU allocations are typed handles (`GpuVec<T>`), borrowed as `GpuView<'a, T>` for read-only access and `GpuViewMut<'a, T>` (a `!Sync`, `!Copy` exclusive handle) for write access. Kernel launches require those borrows, so use-after-free, double-free, and mutable / shared aliasing across kernel boundaries are rejected at compile time. The host-side type system makes the same guarantees Rust already makes for CPU memory.

## Status

Craton Bolt is pre-1.0 research/engineering software and is not yet
recommended for production workloads.

### Compatibility

- Rust MSRV: see `rust-version` in [`Cargo.toml`](Cargo.toml) (currently Rust 1.85)
- GPU: NVIDIA compute capability ≥ 7.0 (`sm_70`, Volta or newer)
- CUDA: 12.x-compatible toolkit/driver
- AMD GPUs (experimental): ROCm 6.x / 7.x, `--no-default-features --features hip,storage`
  — see [`docs/AMD_GPU.md`](docs/AMD_GPU.md) for what is validated
- Host-only development: `--no-default-features --features cuda-stub`

For exact support and current limitations, see
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md), [`docs/INSTALL.md`](docs/INSTALL.md)
and [`CHANGELOG.md`](CHANGELOG.md) (the source of release truth).

### Surface

Projection, filtering, scalar and grouped aggregates, joins,
sorts, set operations, windows, CTEs, subqueries, and the documented scalar
surface are implemented, but support is not synonymous with device-only
execution. Every physical plan and result reports a deterministic planned
`Gpu`, `Host`, or `Hybrid` tier through `planned_execution_tier()`.

Planner-selected radix sorting is the default for supported large Int32/Int64
keys, with host fallback for unsupported layouts. Non-dictionary
EXACT/PREFIX/SUFFIX/CONTAINS `LIKE` and ASCII `UPPER`/`LOWER` have direct CUDA
hardware coverage and are enabled by default; Unicode case mapping and
SUBSTRING/TRIM/CONCAT remain explicit host implementations. Integer
division/remainder uses SQL NULL semantics by default. Decimal division is
rejected unless the caller explicitly enables the legacy non-standard mode.
[`docs/SQL_REFERENCE.md`](docs/SQL_REFERENCE.md) is the authoritative surface
and placement reference; [`docs/CUDARC_ADOPTION.md`](docs/CUDARC_ADOPTION.md)
defines the supported CUDA-backend boundary.
The durable developer references are
[`docs/API_SURFACE.md`](docs/API_SURFACE.md),
[`docs/ENV_VARS.md`](docs/ENV_VARS.md), and
[`docs/CONTRIBUTING_KERNEL.md`](docs/CONTRIBUTING_KERNEL.md).

> **Real GPU execution is a release gate.** Host planning/codegen tests run
> with `cuda-stub`; the canonical self-hosted GPU lane serially runs the full
> ignored device suite plus the split DuckDB/proptest conformance shard. A
> missing or failing GPU runner blocks the canonical workflow.

> **Limitations / not yet production-ready.** See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)
> for the consolidated list of requirements, pre-1.0 caveats, and known
> semantic gaps before you depend on Craton Bolt.

See [`docs/SQL_REFERENCE.md`](docs/SQL_REFERENCE.md) for the exact supported subset.

## What's in the box

| Layer            | What it does                                                                  |
|------------------|-------------------------------------------------------------------------------|
| `src/cuda/`      | Raw CUDA driver FFI, Arrow-aligned device buffers, borrow-checked `GpuVec`, host-side dictionary encoders (i32 and i64 indices). |
| `src/plan/`      | Logical plan AST, lazy `DataFrame` builder, SQL frontend (sqlparser), physical-plan lowering with SSA-shaped IR, string-literal predicate rewriting. |
| `src/jit/`       | PTX codegen — projection kernels, predicate-only kernels, scalar reductions, GROUP BY hash kernels (sentinel-based and valid-flag), float-atomic MIN/MAX via CAS loop, single-pass and multi-pass prefix scan, gather, hash-join build/probe kernels, and bitonic + radix sort kernels. The NVRTC-equivalent driver path (`cuModuleLoadData`) and the `KernelSpec`-keyed module cache are also here. |
| `src/exec/`      | Top-level engine; per-shape executors (scalar / GROUP BY / pre-projection / pre+GROUP BY / wide keys / sentinel-free); GPU and host hash-join executors; GPU and host ORDER BY; GPU and host filter compaction; dictionary registry; host-side aggregate fallbacks for Bool / Utf8. |

## Quick start

### Requirements

- Rust 1.85 or newer. The crate itself is 2021 edition; the 1.85 floor comes
  from the committed `Cargo.lock`, which pins a dependency whose manifest
  declares `edition = "2024"` — older Cargo cannot parse it. A CI matrix leg
  builds on exactly this version.
- An NVIDIA CUDA Toolkit ≥ 12, with `cuda.lib` (Windows) / `libcuda.so` (Linux) on the linker path.
- An NVIDIA GPU with compute capability ≥ 7.0 (Volta or newer) and a driver matching the toolkit.

`cargo check` and `cargo build --lib` work on a host without CUDA installed (everything type-checks). `cargo test` and `cargo bench` require the linker to find `cuda.lib`; the ignored integration tests further require an actual GPU.

### Platform support

- **Linux (x86_64):** supported (NVIDIA; AMD via the experimental `hip` backend).
- **Windows (x86_64 MSVC):** supported.
- **macOS (any arch):** NOT supported — Apple ended CUDA support in 2019. `cargo check --features cuda-stub` works for type-checking only.
- **ARM (aarch64-linux):** in theory supported by Jetson; not tested.

### Build

```bash
git clone https://github.com/craton-co/craton-bolt
cd craton-bolt
cargo build --release
```

Hosts without a CUDA toolkit can type-check the crate with `cargo build --no-default-features --features cuda-stub` — useful for CI and `docs.rs` builds.

AMD GPUs: `cargo build --release --no-default-features --features hip,storage`.
Nothing from ROCm is needed at build time; at run time the HIP runtime and
hiprtc are loaded from `/opt/rocm` (or `$ROCM_PATH`). See
[`docs/AMD_GPU.md`](docs/AMD_GPU.md).

> **Windows note:** `.cargo/config.toml` uses the Rust toolchain's `rust-lld`
> driver for `x86_64-pc-windows-msvc`; no separate LLVM installation is
> required. Run from an MSVC developer environment so the Windows SDK and C
> runtime libraries are discoverable. See
> [`docs/INSTALL.md`](docs/INSTALL.md#windows-linker-rust-lld).

### Run a query

```rust
use std::sync::Arc;
use arrow_array::{Float64Array, Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use craton_bolt::Engine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = Engine::new()?;

    // Register a table.
    let region: Int32Array = (0..1_000_000_i32).map(|i| i % 4).collect();
    let price:  Float64Array = (0..1_000_000_u64).map(|i| i as f64).collect();
    let tax:    Float64Array = (0..1_000_000_u64).map(|_| 0.0825_f64).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("region_id", DataType::Int32,   false),
        Field::new("price",     DataType::Float64, false),
        Field::new("tax",       DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(region), Arc::new(price), Arc::new(tax)])?;
    engine.register_table("sales", batch)?;

    // Execute.
    let handle = engine.sql("SELECT price * tax FROM sales WHERE region_id = 1")?;
    println!("got {} rows", handle.num_rows());
    Ok(())
}
```

> `Engine::new()` requires a CUDA-capable GPU; build/run this on a host with
> the toolkit, or see [`examples/quickstart.rs`](examples/quickstart.rs) for a
> variant that degrades gracefully when no GPU is present.

Behind the scenes for that single line: the SQL is parsed; column references and string literals are rewritten as needed; the logical plan is lowered to a `KernelSpec` of SSA-shaped ops; the codegen emits a fresh PTX module; the CUDA driver assembles it to SASS; the kernel launches one thread per row with predicate gating; a GPU-side prefix-scan + gather compacts the output; the surviving rows download into an Arrow `RecordBatch`.

## Architecture overview

```
                ┌────────── SQL string ──────────┐
                │                                │
                ▼                                ▼
        sqlparser (3rd-party)            DataFrame builder
                │                                │
                └─────────────┬──────────────────┘
                              ▼
                       LogicalPlan AST
                              │
                              │  string-literal rewrite
                              │  (col = 'X' → __idx_col = i32(idx))
                              ▼
                       LogicalPlan
                              │
                              │  physical-plan lowering
                              │  (resolve columns to ordinals, expressions to Op IR)
                              ▼
                       PhysicalPlan
                              │
                              ├── Projection { KernelSpec, ... }
                              └── Aggregate  { pre?, AggregateSpec }
                              │
                              │  per-shape executor selection
                              ▼
                ┌──────────────────────────────────────────────┐
                │  PTX codegen (per kernel)                     │
                │   - projection kernel                         │
                │   - predicate-only kernel                     │
                │   - per-block reduction (SUM / MIN / MAX / …) │
                │   - GROUP BY hash insert + per-aggregate      │
                │   - float MIN/MAX via atom.cas                │
                │   - prefix scan + gather                      │
                └──────────────────────────────────────────────┘
                              │
                              │  CudaModule::from_ptx (calls cuModuleLoadData)
                              ▼
                       cuLaunchKernel
                              │
                              │  download outputs → arrow_array
                              ▼
                        RecordBatch
```

For the long form, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/JIT_PIPELINE.md`](docs/JIT_PIPELINE.md).

## Performance

All GPU numbers below were measured on an **NVIDIA L40S** (49,140 MiB VRAM, CUDA 12.6, driver 595.91.07, 12-vCPU AMD EPYC 9224) at `craton-bolt` `0.13.1` (`dd1f497`) on an idle host. See [`benchmark.md`](benchmark.md) for the full baremetal numbers across all four Criterion suites and the 14-column Sales Q1–Q7 benchmark.

**CPU-side overhead** (plan + lower + codegen, no GPU needed) is **sub-25 µs** per query regardless of dataset size — JIT-compiling every query has negligible cost.

### Compute-Bound CUDA Kernels (10 M rows, Float64, NVIDIA L40S)

| Query | Craton Bolt (GPU) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | Speedup vs PG (12T) |
|---|---:|---:|---:|---:|---:|
| `c1_fma_sum` | **0.414 ms** | 12.00 ms | 20.04 ms | 266.58 ms | **644×** |
| `c2_poly4_sum` | **0.127 ms** | 12.00 ms | 28.90 ms | 326.88 ms | **2,577×** |
| `c3_sphere_filter_sum` | **0.336 ms** | 12.00 ms | 37.09 ms | 260.12 ms | **774×** |
| `c4_weighted_sum` | **0.426 ms** | 11.00 ms | 38.44 ms | 305.03 ms | **717×** |
| `c5_filtered_fma_sum` | **0.417 ms** | 10.00 ms | 31.87 ms | 212.08 ms | **509×** |
| `c6_poly12_sum` | **0.290 ms** | 17.00 ms | 97.13 ms | 449.22 ms | **1,549×** |

### h2o.ai db-benchmark GROUP BY subset (10 M rows, NVIDIA L40S)

| Query | Craton Bolt (GPU) | HeavyDB (Baremetal) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) |
|---|---:|---:|---:|---:|
| `q1_low_card_sum` (100 groups) | **3.79 ms** | 12.00 ms | 12.68 ms | 319.26 ms |
| `q2_med_card_2sum` (10K groups) | **6.47 ms** | 87.00 ms | 57.98 ms | 372.92 ms |
| `q3_two_key_sum` (1M groups) | 51.71 ms | **14.00 ms** | 51.84 ms | 2,313.74 ms |
| `q4_low_card_3avg` (100 groups) | **11.83 ms** | 13.00 ms | 16.95 ms | 433.68 ms |
| `q5_high_card_sum` (1M groups) | 106.59 ms | **10.00 ms** | 367.98 ms | 3,609.90 ms |

### Heavy-arithmetic OLAP (50 M rows, fused multi-operator, NVIDIA L40S)

| Query | Craton Bolt (GPU) | DuckDB 1.5.6 (12T) | PostgreSQL 18.7 (12T) | Speedup vs PG (12T) |
|---|---:|---:|---:|---:|
| 11-op arithmetic chain (`arith`) | **689.88 ms** | 2,573.99 ms | 10,345.39 ms | **15.0×** |
| Filter + 4-op arithmetic (`filtered`) | **168.55 ms** | 406.19 ms | 3,332.76 ms | **19.8×** |

```bash
cargo bench                              # CPU-only (plan, codegen, CPU ref)
BOLT_BENCH_GPU=1 cargo bench            # add the GPU engine path
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). All non-trivial changes need host
coverage and, when they touch a device path, direct tests in the blocking
self-hosted GPU lane. PTX-shape assertions complement device evidence; they do
not replace it. See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md).

## Project layout

```
craton-bolt/
├── Cargo.toml
├── README.md
├── CONTRIBUTING.md
├── RELEASING.md              # maintainer release checklist
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CHANGELOG.md
├── ROADMAP.md
├── docs/
│   ├── INSTALL.md            # prerequisites, build configs, troubleshooting
│   ├── USER_GUIDE.md         # end-to-end usage walkthrough
│   ├── ARCHITECTURE.md       # the layer cake and module map
│   ├── JIT_PIPELINE.md       # SQL → PTX, step by step
│   ├── SQL_REFERENCE.md      # what works, what doesn't
│   ├── API_SURFACE.md        # public API reference
│   ├── ENV_VARS.md           # environment variables and tuning knobs
│   ├── CUDARC_ADOPTION.md     # supported CUDA backend boundary
│   ├── CONTRIBUTING_KERNEL.md # advanced PTX/kernel contribution guide
│   ├── DEVELOPMENT.md        # building, testing, benchmarking
│   ├── FAQ.md                # frequently asked questions
│   ├── BENCHMARKS.md         # measured numbers and methodology
│   ├── COMPETITIVE_BENCHMARKING.md  # how to run fair comparisons
│   ├── internal/             # retired audits and historical engineering notes
│   ├── LIMITATIONS.md        # requirements, pre-1.0 caveats, known gaps
│   ├── MIGRATION_GUIDE.md    # upgrading across breaking changes
│   └── PATH_TO_1.0.md        # current 1.0 milestone plan
├── kernels/                  # archived rust-cuda research; not build input
├── src/
│   ├── lib.rs                # crate root, public re-exports
│   ├── error.rs              # BoltError + BoltResult
│   ├── cuda/                 # driver FFI, GpuVec, dictionaries
│   ├── plan/                 # AST, DataFrame, SQL frontend, physical IR
│   ├── jit/                  # PTX codegen + module loader
│   └── exec/                 # per-shape executors + top-level Engine
├── tests/                   # integration tests: parser, optimizer, aggregates,
│                            #   joins, sorts, GROUP BY paths, string fns, casts,
│                            #   datetime/decimal types, set ops, PTX golden
│                            #   snapshots, proptest fuzzing, DuckDB cross-checks
└── benches/
    ├── query_benchmarks.rs   # criterion + Polars + CPU-ref (small dataset)
    ├── olap_benchmarks.rs    # h2o.ai groupby vs Polars vs DuckDB
    ├── compute_benchmarks.rs # compute-bound GPU/CPU comparison
    ├── regression.rs         # parser/lowering/PTX regression microbench
    └── scaling_benchmarks.rs # large-N and VRAM-pressure device sweep
```

## Security

Security issues should be reported privately per the policy in [SECURITY.md](SECURITY.md). Do not file public GitHub issues for vulnerabilities.

## Releases

Version history and per-release notes live in [`CHANGELOG.md`](CHANGELOG.md). Craton Bolt follows [Semantic Versioning](https://semver.org/); pre-1.0 the public API is unstable and minor bumps may break it.

## Acknowledgements

Craton Bolt stands on the shoulders of [`arrow-rs`](https://github.com/apache/arrow-rs) (columnar memory format), [`sqlparser-rs`](https://github.com/apache/datafusion-sqlparser-rs) (SQL frontend), and NVIDIA's CUDA driver (everything below `cuModuleLoadData`).

*Craton* and *Bolt* are trademarks of Craton Software Company.

## License

Licensed under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`).

By contributing to Craton Bolt, you agree that your contributions will be
licensed under the same AGPL-3.0-only license. See [`CONTRIBUTING.md`](CONTRIBUTING.md)
for details.
