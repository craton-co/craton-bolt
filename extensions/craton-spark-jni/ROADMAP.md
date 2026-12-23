<!-- SPDX-License-Identifier: Apache-2.0 -->

# `craton-spark-jni` Roadmap

This roadmap tracks architectural milestones for `craton-spark-jni`, maintained by
[Craton Software Company](https://craton.com.ar).

---

## Status Summary

| Milestone / RFC | Scope | Status |
| :--- | :--- | :--- |
| **M1: Core JNI & Context Lifecycle** | `BoltExecutorRuntime`, `cuDevicePrimaryCtxRetain`, `StreamPool::for_context`, drop-order safety, `catch_unwind` boundary, `cuda-stub` support | **Completed (Waves 1–5)** |
| **M2: Zero-Copy Arrow FFI Data Plane** | `FFI_ArrowArray` / `FFI_ArrowSchema` import & export, batch coalescing, task-scoped table cleanup, Spark 3.5.3 / Arrow 12.0.1 JDK 25 interop | **Completed (Waves 1–5)** |
| **M3: Plan Lowering & Tier Gatekeeping** | Track A canonical SQL, `EmitterSubplanJson`, `__build_<i>` broadcast aliasing, `planned_execution_tier()` (`Gpu` / `Hybrid` / `Host`) gating | **Completed (Waves 1–5)** |
| **M4: `gpu4j` Device Pointer Interop** | Export device column handles on the shared CUDA Primary Context with `VramSemaphore` accounting for CratonVM `gpu4j` | **Completed (Waves 1–5)** |
| **M5: Direct IR / Substrait Lowering (Track B)** | JSON `SubplanNode` IR implemented (Waves 1–2); binary Substrait deserialization bypassing SQL parsing | **In Progress** |
| **M6: Multi-GPU & CUDA MPS / MIG Support** | Explicit device selection per executor process and multi-device telemetry | **Planned** |
| **M7: Out-of-Core Spill & Streaming Pipelines** | Cooperative `VramSemaphore` + stateless slicing implemented; cooperative Spark spill hooks (`BoltMemoryConsumer`) | **In Progress** |

---

## Details

### Track A -> Track B Plan Lowering
`craton-spark-jni` supports Track A canonical SQL, Scala `BoltPlanEmitter` `EmitterSubplanJson`, and Track B JSON `SubplanNode` IR through `plan_bridge::compile_plan_to_sql`. Direct binary Substrait plan decoding remains planned to eliminate SQL text generation and parsing overhead altogether.

### CUDA Co-Tenancy with CratonVM
`craton-spark-jni` retains the device's CUDA Primary Context (`cuDevicePrimaryCtxRetain`) rather than calling `cuCtxCreate`. This allows CratonVM (`--gpu` / `gpu4j`) and `craton-bolt` PTX kernels to share one context and exchange device-resident column buffers without D2H-then-H2D copies.
