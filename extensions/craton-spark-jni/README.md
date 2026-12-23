# `craton-spark-jni`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

The Rust JNI native bridge connecting **[craton-spark](https://github.com/craton-co/craton-spark)** (Apache Spark Catalyst plugin & CratonVM runtime) with the **[Craton Bolt](https://github.com/craton-co/craton-bolt)** (`0.15.0`) JIT-compiled GPU SQL engine, developed by **[Craton Software Company](https://craton.com.ar)**.

---

## What it does

- **Shares the CUDA Primary Context**: Retains the process CUDA Primary Context (`cuDevicePrimaryCtxRetain`) rather than creating an isolated context, allowing CratonVM (`--gpu` / `gpu4j`) and Bolt PTX kernels to coexist on the same GPU.
- **Zero-copy Arrow C Data Interface**: Imports and exports Spark off-heap columnar batches via `FFI_ArrowArray` and `FFI_ArrowSchema` (`arrow` `53` `ffi`) without row serialization.
- **Plan lowering & tier gatekeeping**: Supports Track A canonical SQL, Track B JSON Subplan IR (`SubplanNode`), and Scala `BoltPlanEmitter` envelopes (`EmitterSubplanJson`), rewriting task table names and positional broadcast aliases (`__build_<i>` -> `__broadcast_<id>`), and exposes Bolt's `planned_execution_tier()` (`Gpu`, `Hybrid`, `Host`).
- **Task-scoped GPU execution & VRAM budgeting**: Executes queries in task-isolated table scopes using `StreamPool::for_context`, `craton-bolt` PTX module caching, and an executor-wide `VramSemaphore` shared with `DeviceColumnRegistry`.
- **Panic-safe JNI boundary**: Wraps every `extern "system"` entrypoint in `std::panic::catch_unwind` and throws `BoltNativeException` instead of aborting the JVM executor.

---

## Requirements & Features

- **Rust MSRV**: `1.85` or newer (`edition = "2021"`).
- **Upstream `craton-bolt`**: `0.15.0` (resolved via `../bolt` in `Cargo.toml` during local workspace development).
- **Cargo features**:
  - `cuda` *(default)*: Enables `craton-bolt/cudarc` and `craton-bolt/storage` for NVIDIA GPU execution (`sm_70`+, CUDA Driver/Toolkit 12+).
  - `cuda-stub`: Enables `craton-bolt/cuda-stub` and `craton-bolt/storage` for compiling and running unit tests without an NVIDIA GPU or CUDA toolkit.

---

## Building & Testing

```bash
# Check and test without a GPU / CUDA toolkit
cargo test --no-default-features --features cuda-stub

# Build the native cdylib with CUDA enabled
cargo build --release

# Run tests on a CUDA-capable host
cargo test --release
```

Output library:
- Linux: `target/release/libcraton_spark_jni.so`
- Windows x86_64: `target/release/craton_spark_jni.dll`

---

## Documentation & Governance

- [Architecture](docs/ARCHITECTURE.md)
- [JNI ABI Specification](docs/JNI_ABI.md)
- [FFI Safety & Memory Contract](docs/FFI_SAFETY.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Roadmap](ROADMAP.md)
- [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Support](SUPPORT.md), [Maintainers](MAINTAINERS.md), [Releasing](RELEASING.md)

---

## License

- The `craton-spark-jni` source code in this repository is licensed under the **[Apache License, Version 2.0](LICENSE)**.
- Compiled binaries (`libcraton_spark_jni`) link against upstream **`craton-bolt`**, which is licensed under **`AGPL-3.0-only`**. See [`NOTICE`](NOTICE) for full third-party attribution and distribution terms.
