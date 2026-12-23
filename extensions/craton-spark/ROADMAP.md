<!-- SPDX-License-Identifier: Apache-2.0 -->

# `craton-spark` Roadmap

This roadmap tracks milestones for **`craton-spark`**, maintained by
[Craton Software Company](https://craton.com.ar).

---

## Status Summary

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **Plugin & Catalyst Fusion** | `BoltSparkPlugin`, `BoltSessionExtensions`, `BoltSparkBridge`, `BoltValidator`, `BoltSchema`, `BoltColumnarRule`, `BoltFusedExec`, `BoltBatchCoalescer`, `BoltBatchIterator` | **Verified** |
| **Native Bridge & Arrow FFI** | `NativeLoader`, `BoltJniBridge`, `ArrowFfi`, Arrow C Data Interface round-trip, `TaskContext` cleanup | **Verified** |
| **Memory & `gpu4j` Interop** | `BoltMemoryConsumer` reservation/spill wired into `BoltBatchIterator` & `BoltGpu4jInterop` (`DtypeCode` 1..4) zero-copy `ArrowColumnVector` export | **Verified** |
| **AQE & Broadcast Join Parity** | Safe `BroadcastQueryStageExec` handling + `BroadcastExchangeExec` / `ReusedExchangeExec` fusion (`BoltBroadcastRegistry`, `BoltBroadcastBridge`, `doCanonicalize`) | **Verified** |
| **Column-Wise Coalescing & Exchange Reuse** | `BoltArrowColumnWriter` column-wise batch coalescing, drop-on-dispatch buffer lifecycle, and canonicalized exchange reuse | **Verified** |
| **True Zero-Copy Device Handover** | Retain Bolt execution output `CUdeviceptr` in VRAM for `BoltFusedExec.executeGpuDevicePointers()` (blocked upstream on `craton-bolt` C API device-pointer return; tracked in `W1-C-001` / `W1-D-006`) | **Blocked (Upstream)** |
| **Cluster Benchmarks & `v0.1.0` Release** | `db-benchmark` (10M/50M) & TPC-H SF100 cluster benchmarks; cut `v0.1.0` git tag | **Planned** (`docker/Dockerfile.executor` added) |
| **Spark 4.0 & Scala 2.13 Cross-Build** | Cross-compile and verify against Apache Spark 4.0.x / Scala 2.13 | **Planned** |
