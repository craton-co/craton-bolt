// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
import org.apache.spark.sql.types.{DoubleType, FloatType, IntegerType, LongType, StringType}
import org.apache.spark.sql.vectorized.{ColumnVector, ColumnarBatch}
import org.apache.spark.unsafe.types.UTF8String
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import ar.com.craton.spark.gpu4j.{BoltGpu4jInterop, GpuDeviceColumn}
import ar.com.craton.spark.jni.{BoltJniBridge, BoltNativeException}

/**
 * Verifies `BoltGpu4jInterop.exportColumn` -> `GpuDeviceColumn` metadata,
 * deterministic `close()`, and `BoltJniBridge.releaseDeviceColumnHandle`.
 */
class BoltGpu4jInteropSuite extends AnyFunSuite with Matchers {

  private def hasActiveGpuLimit: Boolean = {
    BoltSparkPlugin.ensureExecutorInitialized()
    val stats = BoltJniBridge.vramStats()
    stats != null && stats.length >= 2 && stats(1) > 0L
  }

  test("BoltGpu4jInterop.exportColumn exports Int32/Int64/Float32/Float64 and closes deterministically", RequiresGpu) {
    BoltJniBridge.ensureLoaded()
    BoltSparkPlugin.ensureExecutorInitialized()
    val rows = 128

    val intVec = new OnHeapColumnVector(rows, IntegerType)
    val longVec = new OnHeapColumnVector(rows, LongType)
    val floatVec = new OnHeapColumnVector(rows, FloatType)
    val doubleVec = new OnHeapColumnVector(rows, DoubleType)
    for (i <- 0 until rows) {
      intVec.putInt(i, i * 2)
      longVec.putLong(i, i.toLong * 1000L)
      floatVec.putFloat(i, i * 0.5f)
      doubleVec.putDouble(i, i * 1.25d)
    }

    val batch = new ColumnarBatch(
      Array[ColumnVector](intVec, longVec, floatVec, doubleVec),
      rows)

    try {
      val expectedBytes = Seq(rows * 4L, rows * 8L, rows * 4L, rows * 8L)
      val expectedDtypeCodes = Seq(
        BoltGpu4jInterop.DTYPE_INT32,
        BoltGpu4jInterop.DTYPE_INT64,
        BoltGpu4jInterop.DTYPE_FLOAT32,
        BoltGpu4jInterop.DTYPE_FLOAT64)
      val expectedDtypeNames = Seq("int32", "int64", "float32", "float64")
      expectedDtypeCodes shouldBe Seq(1, 2, 3, 4)

      for (colIdx <- 0 until 4) {
        val gpuCol: GpuDeviceColumn = BoltGpu4jInterop.exportColumn(batch, colIdx)
        val handleId = gpuCol.handleId()
        try {
          handleId should be > 0L
          gpuCol.rowCount() shouldBe rows.toLong
          gpuCol.byteLen() shouldBe expectedBytes(colIdx)
          gpuCol.dtypeCode() shouldBe expectedDtypeCodes(colIdx)
          gpuCol.isClosed shouldBe false
          if (hasActiveGpuLimit) {
            gpuCol.devicePtr() should not be 0L
          }
          val info = BoltGpu4jInterop.toGpuArrayInfo(gpuCol)
          info.rowCount() shouldBe rows.toLong
          info.byteLen() shouldBe expectedBytes(colIdx)
          info.dtypeCode() shouldBe expectedDtypeCodes(colIdx)
          info.elementTypeName() shouldBe expectedDtypeNames(colIdx)
        } finally {
          gpuCol.close()
        }

        gpuCol.isClosed shouldBe true
        // Idempotent second close
        gpuCol.close()

        intercept[IllegalStateException] {
          gpuCol.devicePtr()
        }
        // Handle already freed natively; duplicate release must fail cleanly
        intercept[BoltNativeException] {
          BoltJniBridge.releaseDeviceColumnHandle(handleId)
        }
      }
    } finally {
      batch.close()
    }
  }

  test("Arrow-backed columns export without a CPU copy and leave the producer vector intact", RequiresGpu) {
    BoltSparkPlugin.ensureExecutorInitialized()
    val allocator = new org.apache.arrow.memory.RootAllocator(16L * 1024 * 1024)
    val vec = new org.apache.arrow.vector.Float8Vector("d", allocator)
    try {
      vec.allocateNew(64)
      (0 until 64).foreach(i => vec.set(i, i * 0.5))
      vec.setValueCount(64)
      val batch = new ColumnarBatch(Array[ColumnVector](new org.apache.spark.sql.vectorized.ArrowColumnVector(vec)), 64)
      val before = allocator.getAllocatedMemory
      val cols = BoltGpu4jInterop.exportBatch(batch)
      try {
        cols.length shouldBe 1
        cols(0).dtypeCode() shouldBe BoltGpu4jInterop.DTYPE_FLOAT64
        cols(0).rowCount() shouldBe 64L
        cols(0).byteLen() shouldBe 64L * 8L
      } finally {
        cols.foreach(_.close())
      }
      vec.get(63) shouldBe 31.5
      // Export only retained the producer's buffers; nothing extra is left allocated.
      allocator.getAllocatedMemory shouldBe before
    } finally {
      vec.close()
      allocator.close()
    }
  }

  test("vramStats reports [reservedBytes, limitBytes, totalDeviceBytes]") {
    BoltSparkPlugin.ensureExecutorInitialized()
    val stats = BoltJniBridge.vramStats()
    stats.length shouldBe 3
    stats(0) should be >= 0L
    stats(1) should be <= stats(2)
  }

  test("BoltGpu4jInterop.exportColumn handles 0-row primitive columns and rejects NULLs/Utf8") {
    BoltJniBridge.ensureLoaded()
    BoltSparkPlugin.ensureExecutorInitialized()

    val emptyVec = new OnHeapColumnVector(0, LongType)
    val emptyBatch = new ColumnarBatch(Array[ColumnVector](emptyVec), 0)
    try {
      val emptyCol = BoltGpu4jInterop.exportColumn(emptyBatch, 0)
      try {
        emptyCol.rowCount() shouldBe 0L
        emptyCol.byteLen() shouldBe 0L
        emptyCol.devicePtr() shouldBe 0L
        emptyCol.dtypeCode() shouldBe BoltGpu4jInterop.DTYPE_INT64
        BoltGpu4jInterop.toGpuArrayInfo(emptyCol).elementTypeName() shouldBe "int64"
      } finally {
        emptyCol.close()
      }
    } finally {
      emptyBatch.close()
    }

    val nullVec = new OnHeapColumnVector(2, IntegerType)
    nullVec.putInt(0, 10)
    nullVec.putNull(1)
    val nullBatch = new ColumnarBatch(Array[ColumnVector](nullVec), 2)
    try {
      intercept[BoltNativeException] {
        BoltGpu4jInterop.exportColumn(nullBatch, 0)
      }
    } finally {
      nullBatch.close()
    }

    val strVec = new OnHeapColumnVector(2, StringType)
    strVec.putByteArray(0, UTF8String.fromString("a").getBytes)
    strVec.putByteArray(1, UTF8String.fromString("b").getBytes)
    val strBatch = new ColumnarBatch(Array[ColumnVector](strVec), 2)
    try {
      intercept[BoltNativeException] {
        BoltGpu4jInterop.exportColumn(strBatch, 0)
      }
    } finally {
      strBatch.close()
    }
  }
}
