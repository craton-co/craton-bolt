<!-- SPDX-License-Identifier: Apache-2.0 -->

# JNI ABI Specification (`BoltJniBridge`)

This document specifies the JNI boundary between `ar.com.craton.spark.jni.BoltJniBridge` (in
`craton-spark`) and `libcraton_spark_jni` (in `craton-spark-jni`).

---

## 1. Naming & Exception Contract

- **Java class**: `ar.com.craton.spark.jni.BoltJniBridge`
- **Native symbol prefix**: `Java_ar_com_craton_spark_jni_BoltJniBridge_`
- **Exception class**: `ar.com.craton.spark.jni.BoltNativeException` (fallback:
  `java.lang.RuntimeException`)
- **Panic safety**: All entrypoints execute through `error::jni_catch_unwind`. On error or panic, a
  Java exception is pending upon return and the JNI function returns its zero/null sentinel value.

---

## 2. Lifecycle & Diagnostics

| Method | Signature | Contract |
| :--- | :--- | :--- |
| `ping()` | `() -> String` | Returns `"craton-bolt-0.15.0-ready"` matching the pinned `craton-bolt` version. |
| `initExecutor` | `(int gpuDeviceId, long vramLimitBytes, double vramFraction, String ptxCacheDir, boolean ptxCacheEnabled, boolean allowHybrid) -> void` | Retains CUDA primary context on `gpuDeviceId` (stubbed under `cuda-stub` with `total_vram = 0`), initializes `StreamPool::for_context`, attaches `Arc<VramSemaphore>` to `DeviceColumnRegistry::global()`, and opens `craton_bolt::Database` (skipped in `cuda-stub`) with PTX cache settings. |
| `shutdownExecutor()` | `() -> void` | Clears retained `gpu4j` handles and detaches the `VramSemaphore` from `DeviceColumnRegistry::global()`, closes `Database`, and drops `StreamPool` before releasing the primary-context refcount. |
| `vramStats()` | `() -> long[3]` | Returns `[reserved_bytes, max_vram_bytes, total_device_bytes]` for the active executor runtime (under `cuda-stub`, `total_device_bytes == 0` and `max_vram_bytes` reflects `vramLimitBytes` if explicitly set, or `0`). |

---

## 3. Arrow C Data Interface, Tier Check & Execution

- **Zero-copy round-trip (`roundTripArrowFfi`)**:
  `(long inArrayPtr, long inSchemaPtr, long outArrayPtr, long outSchemaPtr) -> long[2]`
  Imports the caller-allocated input `FFI_ArrowArray` / `FFI_ArrowSchema` structs (consuming them per Arrow C Data Interface semantics) into `arrow_array::RecordBatch`, exports the batch back to `outArrayPtr` / `outSchemaPtr`, and returns `[num_rows, num_columns]`.
- **Tier check (`checkExecutionTier`)**:
  `(String schemaJson, String planJsonOrSql, boolean allowHybrid) -> String`
  Registers `"__input_0"` (plus any `"broadcasts"` schemas such as `"__build_0"`) in an in-memory `MemTableProvider`, lowers Track A SQL, Track B `SubplanNode` JSON, or `BoltPlanEmitter` `EmitterSubplanJson`, runs `craton_bolt::plan` optimization/lowering, and returns JSON `{"tier":"Gpu"|"Hybrid"|"Host","eligible":bool,"sql":String,"reason":String,"output_types":[String]}`.
- **Broadcast batch lifecycle**:
  - `registerBroadcastBatchFfi(long broadcastId, long inArrayPtr, long inSchemaPtr) -> void`: imports and registers/replaces `"__broadcast_<broadcastId>"` on the executor `Database` (throws `BoltNativeException` under `cuda-stub`).
  - `unregisterBroadcastBatch(long broadcastId) -> void`: idempotently deregisters `"__broadcast_<broadcastId>"`.
- **Fused SQL / Plan Execution (`executePlanFfi`)**:
  `(long inArrayPtr, long inSchemaPtr, String planJsonOrSql, String inputTableName, long[] broadcastIds, long outArrayPtr, long outSchemaPtr) -> long[8]`
  1. Allocates a unique per-task Bolt table name (e.g. `__input_0_<seq>`) and registers the imported input `RecordBatch` (throws `BoltNativeException` under `cuda-stub`).
  2. Rewrites `inputTableName` (defaulting to `"__input_0"` when null/blank) to the task-scoped table name, and rewrites positional build aliases `"__build_<i>"` (`i in 0..broadcastIds.length`) to `"__broadcast_<broadcastIds[i]>"` outside single-quoted literals.
  3. Executes the lowered SQL on `craton_bolt::Engine`, exports the output `RecordBatch` to `outArrayPtr` / `outSchemaPtr`, and returns `[gpu_compile_time_ns, gpu_kernel_time_ns, pcie_transfer_bytes, kernel_cache_hits, host_fallback_count, rows_in, rows_out, tier_ordinal]` (`tier_ordinal`: `0 = Gpu`, `1 = Hybrid`, `2 = Host`; `pcie_transfer_bytes = 0` when `planned_execution_tier()` is `Host`, and `in_bytes + out_bytes` for `Gpu`/`Hybrid`).
- **Resident GPU table lifecycle & execution**:
  - `registerResidentTableFfi(String tableName, long arrayPtr, long schemaPtr) -> long`: uploads an Arrow FFI batch into GPU VRAM once under `tableName` (rejecting reserved `__input_` / `__broadcast_` prefixes) and returns the row count.
  - `unregisterResidentTable(String tableName) -> void`: idempotently deregisters a cached resident GPU table.
  - `executeResidentPlanFfi(String tableName, String planJsonOrSql, long[] broadcastIds, long outArrayPtr, long outSchemaPtr) -> long[8]`: executes a Track A SQL or Track B JSON subplan directly against the resident GPU table with zero PCIe H2D upload.

---

## 4. `gpu4j` Device Column Handles (`gpu4j_interop.rs`)

- **Export (`exportDeviceColumnFfi`)**:
  `(long inArrayPtr, long inSchemaPtr, int colIndex) -> long[5]`
  Imports the Arrow batch, validates `0 <= colIndex < num_columns`, `null_count == 0`, and primitive
  `DtypeCode`, reserves `byte_len` against the executor's `VramSemaphore` via `OwnedVramLease`
  (throwing `BoltNativeException` on `VramExhausted` or in `cuda-stub` mode for non-empty columns),
  uploads/fences the buffer, and returns `[handle_id, device_ptr, byte_len, row_count, dtype_code]`.
- **Type codes (`DtypeCode`)**:
  - `1`: `Int32`
  - `2`: `Int64`
  - `3`: `Float32`
  - `4`: `Float64`
- **Exported tuple (`[i64; 5]`)**:
  `[handle_id, device_ptr, byte_len, row_count, dtype_code]`
  where `device_ptr` preserves the 64-bit `CUdeviceptr` bit pattern as a `jlong`. Empty 0-row
  columns skip `cuMemAlloc_v2(0)` and return `[handle_id, 0, 0, 0, dtype_code]` (`VramSemaphore` is
  not charged, and `cuda-stub` returns cleanly).
- **Release (`release_handle` / `releaseDeviceColumnHandle`)**:
  Takes `handle_id > 0`; removes and drops the owned `GpuBuffer<T>` and `OwnedVramLease` from
  `DeviceColumnRegistry`. Passing `<= 0` or an already-released handle throws `BoltNativeException`.

---

## 5. Platform Build & `cuda-stub` Contracts

- **Windows (`x86_64-pc-windows-msvc`)**: Uses `rust-lld` (`.cargo/config.toml`) and links CUDA
  12+ `cuda.lib` statically (`kind = "static"` in `craton-bolt` and `src/context.rs`) with `build.rs`
  emitting only `cargo:rustc-link-search=native=...`. The resulting `craton_spark_jni.dll` loads
  `nvcuda.dll` lazily via `cuda.lib`'s `pfn_cu*` thunks.
- **Linux (`x86_64-unknown-linux-gnu`)**: Links `libcuda.so` dynamically (`libcraton_spark_jni.so`).
- **GPU-less CI (`--no-default-features --features cuda-stub` or `--features cuda-stub`)**:
  `ping`, `initExecutor`, `shutdownExecutor`, `vramStats`, `roundTripArrowFfi`, `checkExecutionTier`,
  and 0-row `exportDeviceColumnFfi`/`releaseDeviceColumnHandle` succeed; `registerBroadcastBatchFfi`,
  `executePlanFfi`, and non-empty `exportDeviceColumnFfi` throw `BoltNativeException`.
