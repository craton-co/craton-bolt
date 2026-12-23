<!-- SPDX-License-Identifier: Apache-2.0 -->

# `craton-spark-jni` Benchmarks

This document describes the benchmark targets and measurement methodology for `craton-spark-jni`.
No performance figures are published here until measured on reproducible target hardware.

---

## 1. Benchmark Targets

1. **Arrow C Data Interface Round-Trip Overhead**:
   - Measures pure JNI + `FFI_ArrowArray` / `FFI_ArrowSchema` import/export latency across
     `Int32`, `Int64`, `Float64`, `Decimal128`, `Date32`, and `Utf8` batches (`4,096` to
     `1,048,576` rows).
   - Verifies zero CPU data copies and zero `BufferAllocator` memory leaks.
2. **CUDA Stream Pool Concurrency**:
   - Measures concurrent task throughput across 4–8 executor threads sharing one retained CUDA
     Primary Context and `StreamPool`.
3. **GPU SQL Kernel Execution (via `craton-spark`)**:
   - H2O.ai `db-benchmark` (`10M` and `50M` rows) and TPC-H (`SF10`, `SF100`) executed end-to-end
     through `craton-spark` (`BoltBenchmarkSuite`).

---

## 2. Verified Build & Test Matrix

No synthetic throughput/latency numbers are published here until benchmark suites are run on target hardware. The following build and correctness suites have been verified directly:

| Target / Command | Result | Scope & Environment |
| :--- | :--- | :--- |
| `cargo test --no-default-features --features cuda-stub` | **25 passed, 0 failed** | CPU-only stub build with zero compiler warnings |
| `cargo test --release` | **25 passed, 0 failed** | 12 lib unit tests + `arrow_ffi_roundtrip_test` (3) + `concurrency_vram_stress_test` (3) + `engine_execution_test` (1) + `jni_lifecycle_test` (2) + `plan_bridge_tier_test` (4) |
| `cargo build --release` | **Succeeded** | Native shared library (`libcraton_spark_jni.so` / `craton_spark_jni.dll`) |
| `craton-spark` JVM integration (ScalaTest) | **26/26 passed** | Zero-copy Arrow C Data Interface + JNI bridge verified with Spark `3.5.3` / Arrow `12.0.1` |

---

## 3. Running

- **Native Rust tests (`cuda-stub`)**:
  ```bash
  cargo test --no-default-features --features cuda-stub
  ```
- **Native Rust tests (CUDA GPU)**:
  ```bash
  cargo test --release
  ```
- **End-to-end Spark + JNI benchmarks**: see `docs/BENCHMARKS.md` in `craton-spark`.
