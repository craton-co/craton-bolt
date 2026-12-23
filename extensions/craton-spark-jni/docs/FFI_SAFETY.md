<!-- SPDX-License-Identifier: Apache-2.0 -->

# FFI Safety & Memory Ownership Contract

`craton-spark-jni` crosses two unsafe boundaries: **JNI (`jni-rs`)** and the **Apache Arrow C Data
Interface (`FFI_ArrowArray` / `FFI_ArrowSchema`)**, plus raw **CUDA Driver API** FFI calls. This
document defines the invariants required to keep the Spark executor JVM process safe.

---

## 1. Panic Containment Across JNI

- Unwinding a Rust panic across an `extern "system"` FFI frame is undefined behavior and aborts the
  entire JVM executor process.
- Every JNI entrypoint must delegate to `crate::error::jni_catch_unwind`, which wraps the body in
  `std::panic::catch_unwind(AssertUnwindSafe(...))`.
- Error messages are sanitized (`\0` replaced with `\0` escape text) before calling JNI
  `throw_new` so `CString` construction cannot panic.

---

## 2. Arrow C Data Interface Ownership Rules

When passing `ArrowArray` and `ArrowSchema` addresses between Java (`org.apache.arrow.c.Data`) and
Rust (`arrow::ffi`):

1. **Non-null validation**: Input and output pointer `jlong` values must be non-zero before casting
   to `*mut FFI_ArrowArray` / `*mut FFI_ArrowSchema`.
2. **Single ownership transfer on import**:
   - Java exports into freshly allocated `ArrowArray` / `ArrowSchema` structs.
   - Rust takes ownership via `FFI_ArrowArray::from_raw` / `FFI_ArrowSchema::from_raw` (or
     `arrow::ffi::from_ffi`) so the Arrow C `release` callback fires exactly once when the Rust
     `ArrayData` / `RecordBatch` is dropped.
   - Java must still close its `ArrowArray` / `ArrowSchema` wrappers carefully according to
     `org.apache.arrow.c.Data` conventions so `BufferAllocator` accounting returns to `0`.
3. **Single ownership transfer on export**:
   - Rust writes the exported `FFI_ArrowArray` and `FFI_ArrowSchema` into caller-allocated output
     structs whose `release` callback is initially `null` / empty.
   - Java imports via `Data.importVectorSchemaRoot(...)`, transferring responsibility for invoking
     the Rust-installed `release` callback to the Java `VectorSchemaRoot` (and thus `BufferAllocator`).
4. **Failure cleanup**:
   If validation or execution fails after importing an input batch, Rust drops the imported structs
   normally via RAII, invoking Arrow's release callbacks without leaking JVM off-heap memory.
5. **Cross-ABI verification**:
   Zero-copy Arrow C Data Interface ownership (`ffi::FFI_ArrowArray` / `FFI_ArrowSchema`) has been
   verified end-to-end against Spark 3.5.3 / Arrow 12.0.1 on Windows JDK 25 (`26/26` ScalaTest
   tests passing, alongside `3` Rust `arrow_ffi_roundtrip_test` integration tests).

---

## 3. CUDA Context, Stream Pool & `gpu4j` Handle Safety

- **Struct field drop order (`src/engine.rs`)**: `BoltExecutorRuntime` declares `db`, `stream_pool`,
  `vram_semaphore: Arc<VramSemaphore>`, and `broadcast_ids` **before**
  `context_guard: CudaPrimaryContextGuard`. Because Rust drops struct fields in declaration order,
  `Database` and `StreamPool` always tear down before `CudaPrimaryContextGuard::drop` calls
  `cuDevicePrimaryCtxRelease`.
- **Shutdown & device-switch ordering**: `shutdown_executor` and device-switch re-initialization call
  `DeviceColumnRegistry::global().clear_all()` and `detach_vram_semaphore()` before closing `db` and
  dropping `BoltExecutorRuntime`.
- **Context-bound stream pool (`StreamPool::for_context`)**: `init_executor` creates the pool via
  `StreamPool::for_context(DEFAULT_STREAM_POOL_SIZE, &context_guard)`, binding the retained
  `CUcontext` so both pre-allocated streams and overflow streams created on arbitrary JVM task
  threads execute against the shared primary context; `StreamLease::drop` synchronizes work via
  `cuStreamSynchronize` before returning streams to the pool.
- **VRAM accounting & explicit `gpu4j` handle release**: `init_executor` attaches
  `Arc<VramSemaphore>` to `DeviceColumnRegistry::global()` (detached in `shutdown_executor`), so
  `exportDeviceColumnFfi` allocations count toward `vramStats()` until `release_handle(handle_id)`
  or `clear_all()` drops the owned `GpuBuffer<T>` and `OwnedVramLease`. Double-release and invalid
  handle IDs (`<= 0`) fail with `SparkJniError::Validation` rather than touching freed memory.
