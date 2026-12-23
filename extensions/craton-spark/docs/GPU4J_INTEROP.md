<!-- SPDX-License-Identifier: Apache-2.0 -->

# CratonVM `gpu4j` Interoperability (`BoltGpu4jInterop`)

`ar.com.craton.spark.gpu4j.BoltGpu4jInterop` hands Spark `ColumnarBatch` columns to GPU VRAM as
`GpuDeviceColumn` handles backed by `CUdeviceptr` allocations in the shared CUDA Primary Context.

---

## 1. Shared Context & Ownership

- `craton-spark-jni` retains the device's CUDA Primary Context (`cuDevicePrimaryCtxRetain`) rather
  than creating a separate context, so `gpu4j` kernels and `craton-bolt` share one device address space.
- `exportColumn(batch, colIndex)` and `exportBatch(batch)` call `BoltSparkPlugin.ensureExecutorInitialized()`
  first, so they work on executors that started with `spark.craton.bolt.enabled=false`.
- Each `GpuDeviceColumn` holds `[handleId, devicePtr, byteLen, rowCount, dtypeCode]` and must be
  closed (`try-with-resources` or `close()`, idempotent) to release the device buffer; exported bytes
  count against Bolt's VRAM budget until then. `exportBatch` closes what it already exported if a
  later column fails.
- `BoltJniBridge.vramStats()` returns `[reservedBytes, limitBytes, totalDeviceBytes]`.

---

## 2. Types, Copies & Limitations

- **Wire contract** (`craton-spark-jni` `gpu4j_interop.rs` `DtypeCode`): non-null `int` (`1`, `"int32"`),
  `long` (`2`, `"int64"`), `float` (`3`, `"float32"`), `double` (`4`, `"float64"`). Other types and
  columns containing NULLs are rejected with `BoltNativeException` before any staging.
- **Zero-copy from Arrow**: a column that is already Arrow-backed (an `ArrowColumnVector`, e.g. a
  `BoltFusedExec` result) is exported over the Arrow C Data Interface without a CPU copy; the producer
  vector stays intact. Other Spark vectors are staged into Arrow once.
- **One H2D copy remains**: native code uploads the column into a new device buffer. Bolt query
  results are host-resident Arrow batches, so a device pointer to a result cannot be handed over
  without that upload until Bolt exposes device-resident results.
- **SQL → `gpu4j` pipeline**: run the fused stage columnar and export each result batch:

  ```scala
  val fused = df.queryExecution.executedPlan.collectFirst { case f: BoltFusedExec => f }.get
  fused.executeColumnar().mapPartitions { batches =>
    batches.map { b =>
      val cols = BoltGpu4jInterop.exportBatch(b)
      try runGpu4jKernel(cols.map(BoltGpu4jInterop.toGpuArrayInfo)) finally cols.foreach(_.close())
    }
  }
  ```

- **`craton.gpu.GpuArray`**: `gpu4j` has no factory that adopts an external `CUdeviceptr` (its array
  handles live in CratonVM's device cache), so callers use the raw `GpuArrayInfo` descriptor. Adopting
  device pointers needs a new `gpu4j` API plus a CratonVM `craton_gpu` builtin.
- **Zero-row columns** export with `rowCount = 0`, `byteLen = 0`, `devicePtr = 0`; the handle is still
  valid and must be closed.
