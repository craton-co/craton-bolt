// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import java.math.{BigDecimal => JBigDecimal}
import java.nio.charset.StandardCharsets
import java.util.Arrays

import org.apache.arrow.c.{ArrowArray, ArrowSchema, Data}
import org.apache.arrow.memory.{BufferAllocator, RootAllocator}
import org.apache.arrow.vector._
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import ar.com.craton.spark.jni.BoltJniBridge

/**
 * Verifies zero-copy Arrow C Data Interface round-trip (`roundTripArrowFfi`)
 * across Int32, Int64, Float64, Decimal128, Date32, Utf8, NULL bitmaps, and
 * 0-row batches with zero off-heap `BufferAllocator` leaks.
 */
class BoltArrowFfiRoundTripSuite extends AnyFunSuite with Matchers {

  private def withAllocator(body: BufferAllocator => Unit): Unit = {
    val allocator = new RootAllocator(Long.MaxValue)
    try {
      body(allocator)
      allocator.getAllocatedMemory shouldBe 0L
    } finally {
      allocator.close()
    }
  }

  private def roundTrip(allocator: BufferAllocator, inputRoot: VectorSchemaRoot): VectorSchemaRoot = {
    val inArray = ArrowArray.allocateNew(allocator)
    val inSchema = ArrowSchema.allocateNew(allocator)
    val outArray = ArrowArray.allocateNew(allocator)
    val outSchema = ArrowSchema.allocateNew(allocator)
    try {
      Data.exportVectorSchemaRoot(allocator, inputRoot, null, inArray, inSchema)
      val dims = BoltJniBridge.roundTripArrowFfi(
        inArray.memoryAddress(),
        inSchema.memoryAddress(),
        outArray.memoryAddress(),
        outSchema.memoryAddress())
      dims should not be null
      dims shouldBe Array(inputRoot.getRowCount.toLong, inputRoot.getFieldVectors.size().toLong)
      Data.importVectorSchemaRoot(allocator, outArray, outSchema, null)
    } finally {
      inSchema.close()
      inArray.close()
      outSchema.close()
      outArray.close()
    }
  }

  test("roundTripArrowFfi preserves Int32, Int64, Float64, Decimal128, Date32, Utf8, and NULLs") {
    BoltJniBridge.ensureLoaded()
    withAllocator { allocator =>
      val intVec = new IntVector("c_i32", allocator)
      val longVec = new BigIntVector("c_i64", allocator)
      val doubleVec = new Float8Vector("c_f64", allocator)
      val decVec = new DecimalVector("c_dec", allocator, 18, 4)
      val dateVec = new DateDayVector("c_date", allocator)
      val strVec = new VarCharVector("c_utf8", allocator)

      val rowCount = 4
      val inputRoot = new VectorSchemaRoot(
        Arrays.asList(
          intVec.getField,
          longVec.getField,
          doubleVec.getField,
          decVec.getField,
          dateVec.getField,
          strVec.getField),
        Arrays.asList[FieldVector](intVec, longVec, doubleVec, decVec, dateVec, strVec),
        0)

      try {
        inputRoot.allocateNew()

        intVec.setSafe(0, 42)
        intVec.setNull(1)
        intVec.setSafe(2, -7)
        intVec.setSafe(3, Int.MaxValue)

        longVec.setSafe(0, 10000000000L)
        longVec.setSafe(1, Long.MinValue)
        longVec.setNull(2)
        longVec.setSafe(3, 0L)

        doubleVec.setSafe(0, 3.14159)
        doubleVec.setSafe(1, -0.0)
        doubleVec.setSafe(2, Double.NaN)
        doubleVec.setNull(3)

        decVec.setSafe(0, new JBigDecimal("12345.6789"))
        decVec.setNull(1)
        decVec.setSafe(2, new JBigDecimal("-99.0001"))
        decVec.setSafe(3, new JBigDecimal("0.0000"))

        dateVec.setSafe(0, 19723) // 2024-01-01
        dateVec.setSafe(1, 0)
        dateVec.setNull(2)
        dateVec.setSafe(3, -365)

        strVec.setSafe(0, "craton".getBytes(StandardCharsets.UTF_8))
        strVec.setNull(1)
        strVec.setSafe(2, "".getBytes(StandardCharsets.UTF_8))
        strVec.setSafe(3, "spark-bolt-utf8".getBytes(StandardCharsets.UTF_8))

        inputRoot.setRowCount(rowCount)

        val outRoot = roundTrip(allocator, inputRoot)
        try {
          outRoot.getRowCount shouldBe rowCount
          outRoot.getFieldVectors.size() shouldBe 6

          val outInt = outRoot.getVector("c_i32").asInstanceOf[IntVector]
          outInt.get(0) shouldBe 42
          outInt.isNull(1) shouldBe true
          outInt.get(2) shouldBe -7
          outInt.get(3) shouldBe Int.MaxValue

          val outLong = outRoot.getVector("c_i64").asInstanceOf[BigIntVector]
          outLong.get(0) shouldBe 10000000000L
          outLong.get(1) shouldBe Long.MinValue
          outLong.isNull(2) shouldBe true
          outLong.get(3) shouldBe 0L

          val outDouble = outRoot.getVector("c_f64").asInstanceOf[Float8Vector]
          outDouble.get(0) shouldBe 3.14159
          outDouble.get(1) shouldBe -0.0
          outDouble.get(2).isNaN shouldBe true
          outDouble.isNull(3) shouldBe true

          val outDec = outRoot.getVector("c_dec").asInstanceOf[DecimalVector]
          outDec.getObject(0).compareTo(new JBigDecimal("12345.6789")) shouldBe 0
          outDec.isNull(1) shouldBe true
          outDec.getObject(2).compareTo(new JBigDecimal("-99.0001")) shouldBe 0
          outDec.getObject(3).compareTo(new JBigDecimal("0.0000")) shouldBe 0

          val outDate = outRoot.getVector("c_date").asInstanceOf[DateDayVector]
          outDate.get(0) shouldBe 19723
          outDate.get(1) shouldBe 0
          outDate.isNull(2) shouldBe true
          outDate.get(3) shouldBe -365

          val outStr = outRoot.getVector("c_utf8").asInstanceOf[VarCharVector]
          new String(outStr.get(0), StandardCharsets.UTF_8) shouldBe "craton"
          outStr.isNull(1) shouldBe true
          new String(outStr.get(2), StandardCharsets.UTF_8) shouldBe ""
          new String(outStr.get(3), StandardCharsets.UTF_8) shouldBe "spark-bolt-utf8"
        } finally {
          outRoot.close()
        }
      } finally {
        inputRoot.close()
      }
    }
  }

  test("roundTripArrowFfi handles 0-row batches without leaking off-heap memory") {
    BoltJniBridge.ensureLoaded()
    withAllocator { allocator =>
      val intVec = new IntVector("k", allocator)
      val strVec = new VarCharVector("v", allocator)
      val inputRoot = new VectorSchemaRoot(
        Arrays.asList(intVec.getField, strVec.getField),
        Arrays.asList[FieldVector](intVec, strVec),
        0)
      try {
        inputRoot.allocateNew()
        inputRoot.setRowCount(0)

        val outRoot = roundTrip(allocator, inputRoot)
        try {
          outRoot.getRowCount shouldBe 0
          outRoot.getFieldVectors.size() shouldBe 2
        } finally {
          outRoot.close()
        }
      } finally {
        inputRoot.close()
      }
    }
  }
}
