<!--
applies-to: main
owner: maintainers
generated-fields: ci-matrix (tests/doc_consistency_test.rs)
version-neutral: the crate version and MSRV live in Cargo.toml
-->

# Development

How to build, test, benchmark, and extend Craton Bolt.

## Prerequisites

For full install instructions — supported CUDA Toolkit version, the Cargo
feature matrix, GPU-less builds, and build/link troubleshooting (including the
Windows CUDA v13.2 `__imp_*` linker workaround) — see
[`INSTALL.md`](./INSTALL.md). The summary below is enough to get a contributor
building.

| Tool                     | Why                                                                     |
|--------------------------|-------------------------------------------------------------------------|
| Rust 1.85+               | MSRV, built by its own CI matrix leg. The crate is 2021 edition; the floor comes from a locked dependency that declares `edition = "2024"`. |
| `cargo`                  | Standard.                                                               |
| CUDA Toolkit 12.x        | Provides `cuda.lib` (Windows) / `libcuda.so` (Linux) for the linker.    |
| NVIDIA driver matching the toolkit | Required only for running tests / benchmarks on a real GPU.   |
| NVIDIA GPU with compute capability ≥ 7.0 | Required only for `cargo test -- --ignored` and `cargo bench` with `BOLT_BENCH_GPU=1`. |

If you don't have CUDA installed yet:

- **Linux**: see [NVIDIA's package manager instructions](https://developer.nvidia.com/cuda-downloads). Make sure `/usr/local/cuda/lib64` is in `LD_LIBRARY_PATH` and `/usr/local/cuda/lib64/stubs` (or the equivalent) provides `libcuda.so` for the linker.
- **Windows**: install the CUDA Toolkit from the [official installer](https://developer.nvidia.com/cuda-toolkit). The installer adds `cuda.lib` to the linker path (`%CUDA_PATH%\lib\x64`) automatically when you open a fresh Developer Command Prompt.
- **macOS**: NVIDIA dropped Mac support years ago; you cannot run Craton Bolt on a Mac with an actual GPU. `cargo check` still works.

## What works without CUDA

The `cuda-stub` feature makes the entire crate (including tests) compile,
link, and run on hosts with no CUDA toolkit installed — every FFI entry
is replaced by a Rust shim returning `CUDA_ERROR_STUB`, which surfaces as
`BoltError::Other("cuda-stub mode: no GPU support compiled in")` at
runtime. Use it for CI matrix cells without a CUDA toolkit, on `docs.rs`,
and on developer Macs:

```bash
# Type-check + run all offline tests (host-side helpers, PTX-shape
# snapshots, parser tests, memory-soundness compile-fail doctests).
cargo check  --lib --tests --no-default-features --features cuda-stub
cargo test   --lib --tests --no-default-features --features cuda-stub
cargo test   --doc --test memory_tests --no-default-features --features cuda-stub

# `cargo doc` for docs.rs reproduction.
cargo doc    --no-deps --no-default-features --features cuda-stub
```

Without `--features cuda-stub`, the crate still type-checks on a
CUDA-less host (the FFI declarations are just `#[link(name = "cuda")]`
symbols resolved at link time), but `cargo test` / `cargo bench` will
fail at link time because they actually try to resolve `nvcuda.dll` /
`libcuda.so`.

Tests whose ignore reason starts with `gpu:` genuinely launch kernels. They
require a real device and run with the default `cudarc` backend:

```bash
BOLT_BENCH_GPU=1 cargo test -- --ignored --test-threads=1
```

## Continuous integration

The blocking workflow is `.github/workflows/ci.yml`, with one faithful local
rehearsal, `../scripts/ci_local.sh`. `dco.yml` checks sign-offs on pull requests, and
`bench-history.yml` records scheduled GPU benchmark history (informational,
never blocking — see [`BENCHMARKS.md`](BENCHMARKS.md#scheduled-benchmark-history)).

### Workflow and job matrix

Generated from `.github/workflows/*.yml` by `tests/doc_consistency_test.rs`
(`ci_matrix_doc_is_current`); refresh with `BOLT_REGENERATE_DOCS=1 cargo test
--test doc_consistency_test --no-default-features --features cuda-stub`.

<!-- ci-matrix:begin (generated — do not edit by hand) -->
| Workflow | Triggers | Job | Name | Runs on |
|---|---|---|---|---|
| `bench-history.yml` | schedule, workflow_dispatch | `gpu-bench` | gpu benchmark history (self-hosted NVIDIA GPU) | `[self-hosted, gpu]` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `build` | build (${{ matrix.os }}, ${{ matrix.toolchain }}) | `${{ matrix.os }}` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `feature-build` | feature build (flight + substrait) | `ubuntu-latest` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `public-api` | public API snapshot | `ubuntu-latest` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `doc` | doc (docs.rs parity) | `ubuntu-latest` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `package` | package (cargo publish --dry-run) | `ubuntu-latest` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `coverage` | coverage (host, >=60% lines) | `ubuntu-latest` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `cargo-deny` | cargo deny (advisories + licenses + bans) | `ubuntu-latest` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `cargo-deny-all-features` | cargo deny (all-features, blocking) | `ubuntu-latest` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `gpu-integration` | gpu integration (self-hosted NVIDIA GPU) | `[self-hosted, gpu]` |
| `ci.yml` | push, pull_request, schedule, workflow_dispatch | `arm64-check` | build & test (ubuntu-24.04-arm, cuda-stub) | `ubuntu-24.04-arm` |
| `dco.yml` | pull_request | `dco-check` | DCO Sign-off Check | `ubuntu-latest` |
| `release.yml` | push, workflow_dispatch | `release` | release (publish craton-bolt to crates.io and GitHub Releases) | `ubuntu-latest` |
| `release.yml` | push, workflow_dispatch | `promote-and-publish-extensions` | promote extensions and publish all to crates.io | `ubuntu-latest` |
<!-- ci-matrix:end -->

### CI truth table

| Gate | Hosted CI | `../scripts/ci_local.sh` | Blocking |
|------|-----------|---------------|----------|
| fmt, strict clippy, host tests, doctests | Linux/Windows; stable + MSRV where applicable | same `cuda-stub` flags | yes |
| default `cudarc`, `flight`, `substrait` | compile plus executable feature smokes | same | yes |
| rustdoc public API snapshot | pinned cargo-public-api + nightly | identical | yes |
| DuckDB/reference and property tests | separate `reference-tests` shard | same | yes |
| line coverage | `--lib --tests`, `src/cuda` excluded, minimum 60% | identical | yes |
| cargo-deny licenses/advisories/all-features | pinned setup | locked local tool install | yes |
| package/publish dry-run | clean tree, no `--allow-dirty` | identical | yes |
| live CUDA | self-hosted runner, serialized ignored suite | when `BOLT_LOCAL_GPU=1` | yes |

All third-party actions are pinned by commit SHA. A missing self-hosted GPU
runner leaves the required job queued; it cannot report a false-green result.
Dependabot tracks Cargo and GitHub Actions updates weekly.

## Build commands

```bash
# Full default build.
cargo build --release

# Library only.
cargo build --lib

# Quick ordinary check (heavy reference engines are excluded).
cargo check --lib --tests

# DuckDB/Polars reference shards.
cargo test --features reference-tests --test diff_duckdb
cargo bench --features reference-benches --bench query_benchmarks

# Format.
cargo fmt

# CI-equivalent lint.
cargo clippy --lib --tests --no-default-features --features cuda-stub -- -D warnings
```

## Test commands

```bash
# All non-ignored tests. Requires cuda.lib on linker path.
cargo test

# Just the library's inline tests.
cargo test --lib

# Just one integration test file.
cargo test --test e2e_tests
cargo test --test memory_tests

# Live-GPU tests. Requires an actual NVIDIA GPU and must be serialized.
BOLT_BENCH_GPU=1 cargo test -- --ignored --test-threads=1

# Run a single test by name (substring match).
cargo test ptx_for_trivial_select_contains
```

### What the three test flavours mean

1. **Pure-host unit tests** (`#[test]`, no `#[ignore]`). Always run. Examples: `pack_keys_two_int32`, `sql_substring_unicode_round_down_at_start`, `unify_numeric` behaviour, dictionary dedup.
2. **PTX-shape tests** (`#[test]`, no `#[ignore]`). Always run. Emit a PTX string and assert that it contains specific instructions / labels / parameter declarations. They don't need a GPU but catch JIT regressions.
3. **Live-GPU tests** (`#[test] #[ignore = "gpu:…"]`). Skipped by ordinary
   loops and mandatory in the self-hosted gate. They require `cuda.lib`, an
   actual GPU, and `--test-threads=1`.

## Benchmark commands

```bash
# Ordinary benchmarks.
cargo bench

# Add reference engines and the GPU path.
BOLT_BENCH_GPU=1 cargo bench --features reference-benches           # bash
$env:BOLT_BENCH_GPU="1"; cargo bench --features reference-benches   # PowerShell

# A single bench group.
cargo bench --bench query_benchmarks -- plan
cargo bench --bench query_benchmarks -- polars
cargo bench --bench query_benchmarks -- engine_execute   # GPU only
```

Criterion writes HTML reports to `target/criterion/`. The bench file is `benches/query_benchmarks.rs`.

## Project workflow

### Adding a new SQL feature

1. **Decide where it lowers.** New unary op? Add a variant to `Expr` in `src/plan/logical_plan.rs`. New aggregate? Add to `AggregateExpr`. New plan node? Add to `LogicalPlan`.
2. **Teach the SQL frontend.** Walk to the appropriate match in `src/plan/sql_frontend.rs` and add the case. Add a `parse_*` test in `tests/e2e_tests.rs`.
3. **Teach the lowering.** `src/plan/physical_plan.rs::lower` may need a new op or a new physical-plan shape.
4. **Teach the codegen.** `src/jit/ptx_gen.rs` (or a sibling) for new ops. Add a PTX-shape test in the same file.
5. **Teach the executor.** `src/exec/engine.rs::execute` may need a new dispatch branch, or one of the per-shape executors may need updating.
6. **Add an `#[ignore]`-gated live-GPU test** that runs the new shape end-to-end.

### Adding a new aggregate path

The pattern: write a self-contained executor in `src/exec/<your_executor>.rs`, expose a public `pub fn execute_<shape>(plan, batch) -> BoltResult<RecordBatch>`, then wire it into `Engine::execute`'s match in `src/exec/engine.rs`.

Look at `src/exec/groupby_with_pre.rs` for a recent example. The pattern is:

1. Validate the plan shape.
2. Materialise inputs as host or device columns.
3. JIT-compile + launch any kernels.
4. Download + post-process.
5. Pack into a `RecordBatch` matching the plan's `output_schema`.

### Adding a new PTX kernel

Place it in `src/jit/<your_kernel>.rs`. Expose a `pub fn compile_<name>_kernel(...) -> BoltResult<String>` and a `pub const <NAME>_ENTRY: &str = "..."` constant for the symbol-lookup name.

Conventions:

- Target `sm_70`, version `7.5`, 64-bit addressing.
- One thread per row (1D launch) by default.
- Bounds check at the top with `setp.ge.s32 %p, %tid, %n_rows; @%p bra DONE`.
- Globalise every pointer parameter with `cvta.to.global.u64` before use.
- Generous `.reg` declarations (PTX `.reg` only allocates names, not physical registers).
- All errors flow through `BoltResult`. No `unwrap` in the codegen.

Add a PTX-shape test in the same file:

```rust
#[test]
fn kernel_contains_expected_instructions() {
    let ptx = compile_my_kernel(...).expect("emit");
    assert!(ptx.contains(".version 7.5"));
    assert!(ptx.contains("ld.global.s32"));
    assert!(ptx.contains("DONE:"));
}
```

### Adding a new dtype

This is a big change. You'd need:

- A variant in `src/plan/logical_plan.rs::DataType`.
- `byte_width()` and `unify_numeric` updates.
- Arrow type mapping in `src/exec/engine.rs::plan_dtype_to_arrow` and the inverse.
- A variant in `src/exec/engine.rs::DeviceCol` plus upload / alloc_zeros / download.
- PTX type-suffix tables in `src/jit/ptx_gen.rs` for `ld.global.<ty>` and `st.global.<ty>`.
- Per-dtype kernels in `src/jit/agg_kernels.rs` and `src/jit/prefix_scan.rs`.

Open an issue first.

## Recovering from common errors

### `error: linking with link.exe failed: cannot open input file 'cuda.lib'`

The CUDA Toolkit isn't installed or isn't on the linker path.

- Windows: install the toolkit and reopen the terminal. Verify `where cl` returns the MSVC compiler and `%CUDA_PATH%\lib\x64\cuda.lib` exists.
- Linux: install the toolkit and verify `ld -lcuda --verbose 2>&1 | head` finds `libcuda.so`.

Or just use `cargo check --lib` instead, which doesn't invoke the linker.

### `error[E0277]: ... doesn't implement Debug`

A test is calling `.expect_err(...)` on a result whose `T` doesn't implement `Debug`. The fix is to match on the `Result` instead:

```rust
// Before (won't compile):
let err = some_call().expect_err("must error");

// After (compiles):
match some_call() {
    Ok(_) => panic!("must error"),
    Err(e) => assert!(matches!(e, BoltError::Other(_))),
}
```

This bites tests that touch `GpuVec`, `DeviceCol`, `GatheredCol`, `DictionaryColumn`, or any wrapper that holds a non-Debug `GpuVec` inside.

### `error: cannot find macro 'println' in this scope` in `criterion` output

Polars 0.42 pulls in a lot. Cold builds take 3–6 minutes. Be patient on the first `cargo bench`; subsequent builds are fast.

### Tests pass but `cargo bench` hangs

Criterion benchmarks need a quiet machine. Close Chrome, Slack, Spotify. The `cpu_reference` and `polars` benches in particular are sensitive to background CPU work.

## Project conventions

- **One-line `///` doc comments** on public items. Longer prose goes in `//!` module-level docs.
- **`// SAFETY:` comments** on every `unsafe` block explaining the invariant.
- **`BoltResult<T>`** everywhere a fallible operation could happen in library code. Never `unwrap()` in `src/`.
- **`#[cfg(test)] mod tests`** at the bottom of each file for unit tests.
- **No `panic!()`** in library code. Tests can panic; benches can panic; library code returns errors.
- **`debug_assert!`** for invariants the type system can't express but you want to catch in debug builds.

## Where to ask for help

Open an issue with the [`question`] label. Include the query, the API call, and the exact error.

## Licensing

Craton Bolt is Apache-2.0-licensed. See [`../LICENSE`](../LICENSE) for the
canonical text and [`../NOTICE`](../NOTICE) for third-party attribution.

Two practical implications for day-to-day work:

1. **Every new `.rs` file needs an SPDX header.** Put it on line 1:

   ```rust
   // SPDX-License-Identifier: Apache-2.0
   ```

   Then a blank line, then your module's existing first line (`//!` docs,
   `use` statements, whatever). The CI lint script (forthcoming) will
   reject files without this header.

2. **Vendoring third-party code requires a NOTICE update.** If you copy
   in code from another project, add an entry to
   [`../NOTICE`](../NOTICE) crediting the upstream. If the third-party
   project is under a different license, check Apache-2.0 compatibility
   first (most permissive licenses — MIT, BSD-2 / -3, ISC, Zlib — are
   fine; other copyleft licenses need maintainer review; GPL/AGPL-only and Apache-2.0-incompatible terms are not allowed).

3. **Dev-dependencies don't need NOTICE entries** unless they're shipped
   in the published artifact. Criterion and Polars (both dev-only) are
   already mentioned in NOTICE but aren't redistributed by the crate
   itself.
