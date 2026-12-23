# Changelog

All notable changes to `craton-spark-jni` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `craton-spark-jni` crate (`cdylib` + `rlib`) targeting `craton-bolt` `0.15.0`, `arrow` `53` (`ffi`), and `jni` `0.21`.
- Process-wide `BoltExecutorRuntime` (`Mutex<Option<Arc<BoltExecutorRuntime>>>`), CUDA primary context retention (`cuDevicePrimaryCtxRetain`), and context-bound non-blocking `StreamPool::for_context`.
- `cuda` (default) and `cuda-stub` Cargo feature flags for CPU-only CI and development builds.
- Arrow C Data Interface (`FFI_ArrowArray` / `FFI_ArrowSchema`) zero-copy batch import/export and `[num_rows, num_columns]` round-trip JNI entrypoint.
- Plan bridge supporting Track A canonical SQL, Track B JSON `SubplanNode` IR, and Scala `BoltPlanEmitter` `EmitterSubplanJson`, with parameterized `Timestamp(<unit>, <tz>)` mapping (`Timestamp(Microsecond, UTC)`), `planned_execution_tier()` (`Gpu` / `Hybrid` / `Host`) gating, custom `input_table_name` rewriting, and positional `__build_<i>` -> `__broadcast_<id>` aliasing.
- `VramSemaphore` with bounded contention backoff, stateless `Filter`/`Project` slice chunking, fallback telemetry (`pcie_transfer_bytes = 0` on `Host` or runtime fallback), and `DeviceColumnRegistry` attach/detach wiring for `gpu4j` device column handles.
- Safe drop-order invariants in `BoltExecutorRuntime` ensuring `Database`, `StreamPool`, and `DeviceColumnRegistry` handles tear down before `CudaPrimaryContextGuard`.
- `std::panic::catch_unwind` FFI safety boundary converting Rust panics and errors to `BoltNativeException`.
- Native Windows x86_64 release DLL and Linux x86_64 shared library builds, Rust unit/integration test suites (`--release` and `--features cuda-stub`), and `craton-spark` ScalaTest JNI integration suite.
- Governance, JNI ABI, FFI safety, architecture, and issue-tracker documentation.
