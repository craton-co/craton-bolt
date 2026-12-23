<!-- SPDX-License-Identifier: Apache-2.0 -->

# `craton-spark-jni` Architecture

This document describes the internal architecture of **`craton-spark-jni`**, developed by
[Craton Software Company](https://craton.com.ar).

---

## 1. Crate Overview

`craton-spark-jni` builds as both a C-ABI shared library (`cdylib`, `libcraton_spark_jni.so` /
`craton_spark_jni.dll`) and a Rust library (`rlib`) for unit testing. It links against
`craton-bolt` `0.15.0` (`arrow` `53`, `jni` `0.21`) with two Cargo features:

- `cuda` *(default)*: Enables `craton-bolt/cudarc` and `craton-bolt/storage` for NVIDIA GPU execution.
- `cuda-stub`: Enables `craton-bolt/cuda-stub` and `craton-bolt/storage` so builds and unit tests run
  without an NVIDIA GPU or CUDA driver.

### Platform CUDA Linking (`build.rs` & `context.rs`)

- **Windows (`cuda.lib` static stub)**: CUDA 12+ on Windows ships `cuda.lib` as a static loader stub
  (`pfn_cu*` lazy-loading `nvcuda.dll`), not a DLL import library. Both `craton-bolt` and
  `src/context.rs` declare `#[cfg_attr(target_os = "windows", link(name = "cuda", kind = "static"))]`
  while `build.rs` emits only `cargo:rustc-link-search=native=...` (never `rustc-link-lib=cuda`) so
  `rust-lld` / MSVC does not emit unresolved `__imp_cu*` imports.
- **Linux / Unix (`libcuda.so`)**: `src/context.rs` links `cuda` dynamically (`#[cfg_attr(not(target_os = "windows"), link(name = "cuda"))]`), and `build.rs` probes `CUDA_PATH` as well as standard toolkit/stub library directories (`/usr/local/cuda/lib64`, `/usr/local/cuda/lib64/stubs`, etc.).
- **`cuda-stub` parity**: `build.rs` returns early when `CARGO_FEATURE_CUDA_STUB` is set, and
  `src/context.rs` swaps in `mod stub_ffi` (`#[allow(dead_code, unused_variables, non_snake_case)]`).
  `CudaPrimaryContextGuard::retain` succeeds in stub mode with `is_stub() == true` and
  `total_vram_bytes() == 0`, while `Database::open` is skipped (`db: None`) and GPU-only operations
  return `SparkJniError::Unsupported` / `BoltError::Unsupported`.

---

## 2. Runtime, CUDA Co-Tenancy & Teardown (`context.rs`, `engine.rs`)

Because Apache Spark executors run on CratonVM with `--gpu` / `gpu4j` in the same OS process:

1. **Primary Context Retention (`CudaPrimaryContextGuard`)**:
   - Retains the device's existing CUDA Primary Context via `cuDevicePrimaryCtxRetain` (never
     `cuCtxCreate`), binds it with `cuCtxSetCurrent`, and exposes `verify_current_context()`
     (`cuCtxGetCurrent` + `cuCtxGetDevice`).
   - Latches `craton-bolt`'s process-wide `cudarc` device cell (`BOLT_LATCHED_DEVICE` /
     `craton_bolt::cuda::CudaContext::new`) to the assigned `gpu_device_id` on first retain so
     `GpuBuffer` allocations cannot default to ordinal `0`, and rejects switching to a different GPU
     ordinal within the same executor process.
   - Releases its refcount on drop via `cuDevicePrimaryCtxRelease`.
2. **Deterministic `BoltExecutorRuntime` Teardown Order (`engine.rs`)**:
   - Rust drops struct fields in declaration order. `BoltExecutorRuntime` declares `db: Option<Database>`,
     `stream_pool: StreamPool`, and `vram_semaphore: Arc<VramSemaphore>` **before** `context_guard`
     (which is declared last). On `shutdown_executor()`, `DeviceColumnRegistry::global().clear_all()`
     and `detach_vram_semaphore()` run first, `db.close()` shuts down the Bolt runtime, and `db` and
     `stream_pool` drop before `CudaPrimaryContextGuard` releases the Primary Context refcount.
3. **Non-Blocking CUDA Stream Pool (`StreamPool::for_context`)**:
   - `init_executor` initializes `StreamPool::for_context(DEFAULT_STREAM_POOL_SIZE, &context_guard)`
     (default `16` `CU_STREAM_NON_BLOCKING` streams). Storing the retained `CUcontext` on `StreamPool`
     ensures overflow stream creation (`checkout()` when all pooled streams are busy) and
     `StreamLease`/`StreamPool` teardown bind the Primary Context even on arbitrary JVM task threads.
   - `StreamLease::drop` synchronizes the stream (`cuStreamSynchronize`) before returning it to the
     pool (or destroying overflow streams). In `cuda-stub` mode, synthetic stream tokens are used.
4. **VRAM Accounting & Reservation (`VramSemaphore`)**:
   - Tracks an executor-wide atomic `Arc<VramSemaphore>` (`reserved_bytes`, `max_vram_bytes`,
     `total_device_bytes`, queried via `cuDeviceTotalMem_v2` / `cuMemGetInfo_v2`).
   - Provides both scoped `VramLease<'_>` (`try_acquire`) for `execute_with_vram_control` and
     `'static`-friendly `OwnedVramLease` (`try_acquire_owned`) for `DeviceColumnRegistry`.
   - `init_executor` attaches `Arc::clone(&vram_semaphore)` to `DeviceColumnRegistry::global()`, and
     `shutdown_executor` detaches it.

---

## 3. Error & Panic Containment (`error.rs`)

- Every JNI entrypoint runs inside `jni_catch_unwind`, which wraps the Rust closure in
  `std::panic::catch_unwind(AssertUnwindSafe(...))`.
- Any `SparkJniError` (`Bolt`, `Arrow`, `Jni`, `Json`, `Cuda`, `Validation`, `Unsupported`,
  `VramExhausted`, `Panic`) is formatted (with interior NUL bytes sanitized) and thrown as
  `ar.com.craton.spark.jni.BoltNativeException` (falling back to `java.lang.RuntimeException` if the
  exception class cannot be resolved).

---

## 4. Arrow C Data Interface Data Plane & Plan Bridge

```text
Spark JVM (ColumnarBatch / VectorSchemaRoot)
  │  Data.exportVectorSchemaRoot -> (FFI_ArrowArray*, FFI_ArrowSchema*) as jlong
  ▼
craton-spark-jni (Arrow 53 FFI import -> RecordBatch)
  │  task-scoped registration ("__input_0", "__build_table", ...)
  ▼
craton-bolt 0.15.0 Engine (planned_execution_tier -> PTX JIT + CUDA execution)
  │  output RecordBatch -> Arrow 53 FFI export
  ▼
Spark JVM (Data.importVectorSchemaRoot -> VectorSchemaRoot / ColumnarBatch)
```

---

## 5. `gpu4j` Device Column Handover (`gpu4j_interop.rs`)

`DeviceColumnRegistry` manages explicit handle-based GPU buffer ownership for CratonVM `gpu4j`
consumers:
- Supports non-null `Int32`, `Int64`, `Float32`, and `Float64` columns (`DtypeCode`).
- Returns `[handle_id, device_ptr, byte_len, row_count, dtype_code]`.
- Handles empty 0-row columns via `GpuBuffer::empty()` (`device_ptr = 0`, `byte_len = 0`) without
  calling `cuMemAlloc_v2(0)`.
- Reserves `byte_len` against the attached `Arc<VramSemaphore>` via `OwnedVramLease` inside
  `DeviceColumnAllocation`, returning `SparkJniError::VramExhausted` if the budget would be exceeded
  and releasing the lease deterministically when `release_handle`, `release_device_ptr`, or
  `clear_all` drops the allocation.
- Synchronizes any `StreamLease` used during upload/export (`lease.synchronize()`) and fences
  recorded streams (`GpuBuffer::fence_recorded_streams()`) prior to handing `CUdeviceptr` to Java.
- Retains `GpuBuffer<T>` in a process-wide registry until Java explicitly calls release or the
  executor shuts down (`clear_all`).
