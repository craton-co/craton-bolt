// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.apache.arrow.memory.BufferAllocator
import org.apache.spark.{SparkEnv, TaskContext}
import org.apache.spark.memory.{MemoryConsumer, MemoryMode, TaskMemoryManager}
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference}
import org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.types.{DoubleType, IntegerType}
import org.apache.spark.sql.util.BoltSparkBridge
import org.apache.spark.sql.vectorized.{ColumnVector, ColumnarBatch}

import ar.com.craton.spark.exec.BoltBatchCoalescer
import ar.com.craton.spark.memory.BoltMemoryConsumer

/**
 * Verifies `BoltBatchCoalescer` batch accumulation across small 4,096-row batches,
 * `BoltMemoryConsumer` staging reservation/spill hooks, and constrained VRAM fallback.
 */
class BoltMemoryAndSpillSuite extends SparkTestBase {

  private def buildSmallBatch(startId: Int, rows: Int): ColumnarBatch = {
    val idVec = new OnHeapColumnVector(rows, IntegerType)
    val valVec = new OnHeapColumnVector(rows, DoubleType)
    var i = 0
    while (i < rows) {
      idVec.putInt(i, startId + i)
      valVec.putDouble(i, (startId + i) * 0.5)
      i += 1
    }
    new ColumnarBatch(Array[ColumnVector](idVec, valVec), rows)
  }

  private def testAttributes: Seq[Attribute] = Seq(
    AttributeReference("id", IntegerType, nullable = false)(),
    AttributeReference("v", DoubleType, nullable = false)()
  )

  private def withChildAllocator(name: String)(body: BufferAllocator => Unit): Unit = {
    val allocator = BoltSparkBridge.rootAllocator.newChildAllocator(name, 0L, Long.MaxValue)
    try {
      body(allocator)
      allocator.getAllocatedMemory shouldBe 0L
    } finally {
      allocator.close()
    }
  }

  test("BoltBatchCoalescer accumulates small 4096-row batches up to targetBatchRows without leaks") {
    withChildAllocator("test-coalescer-accumulate") { allocator =>
      val coalescer = new BoltBatchCoalescer(
        inputAttributes = testAttributes,
        timeZoneId = "UTC",
        allocator = allocator,
        targetBatchRows = 32768,
        coalesceFullPartition = false)
      try {
        var emittedCounts = Seq.empty[Int]
        // Feed 10 batches of 4,096 rows = 40,960 rows; 8th batch hits 32,768.
        for (b <- 0 until 10) {
          val batch = buildSmallBatch(b * 4096, 4096)
          try {
            coalescer.append(batch).foreach { root =>
              emittedCounts :+= root.getRowCount
              coalescer.resetAfterConsume()
            }
          } finally {
            batch.close()
          }
        }
        coalescer.flush().foreach { root =>
          emittedCounts :+= root.getRowCount
          coalescer.resetAfterConsume()
        }

        emittedCounts shouldBe Seq(32768, 8192)
        coalescer.numBufferedRows shouldBe 0
      } finally {
        coalescer.close()
      }
    }
  }

  test("BoltBatchCoalescer with coalesceFullPartition=true buffers until flush") {
    withChildAllocator("test-coalescer-full-partition") { allocator =>
      val coalescer = new BoltBatchCoalescer(
        inputAttributes = testAttributes,
        timeZoneId = "UTC",
        allocator = allocator,
        targetBatchRows = 4096,
        coalesceFullPartition = true)
      try {
        for (b <- 0 until 3) {
          val batch = buildSmallBatch(b * 4096, 4096)
          try {
            coalescer.append(batch) shouldBe None
          } finally {
            batch.close()
          }
        }
        val flushed = coalescer.flush()
        flushed.isDefined shouldBe true
        flushed.get.getRowCount shouldBe 12288
        coalescer.resetAfterConsume()
      } finally {
        coalescer.close()
      }
    }
  }

  test("BoltMemoryConsumer grows a reservation to a total and refuses what Spark cannot grant") {
    val tmm = new TaskMemoryManager(SparkEnv.get.memoryManager, 0L)
    val consumer = new BoltMemoryConsumer(tmm)
    try {
      consumer.reserve(4L * 1024L * 1024L) shouldBe true
      consumer.getUsed shouldBe 4L * 1024L * 1024L
      consumer.reserve(2L * 1024L * 1024L) shouldBe true // already covered
      consumer.getUsed shouldBe 4L * 1024L * 1024L
      consumer.reserve(1024L * 1024L * 1024L * 1024L) shouldBe false
      consumer.getUsed shouldBe 4L * 1024L * 1024L
      consumer.spill(1024L, null) shouldBe 0L
      consumer.releaseAll()
      consumer.getUsed shouldBe 0L
    } finally {
      consumer.releaseAll()
      tmm.cleanUpAllAllocatedMemory() shouldBe 0L
    }
  }

  test("A refused reservation dispatches a streaming batch early and fails a full-partition buffer clearly") {
    withChildAllocator("test-coalescer-memory") { allocator =>
      val limit = 256L * 1024L
      val streaming = new BoltBatchCoalescer(testAttributes, "UTC", allocator, targetBatchRows = 1000000,
        reserve = bytes => bytes <= limit)
      try {
        val emitted = (0 until 20).flatMap { b =>
          val batch = buildSmallBatch(b * 4096, 4096)
          try streaming.append(batch).map { root => val n = root.getRowCount; streaming.resetAfterConsume(); n }
          finally batch.close()
        }
        emitted should not be empty
        emitted.forall(_ < 1000000) shouldBe true
      } finally {
        streaming.close()
      }

      val full = new BoltBatchCoalescer(testAttributes, "UTC", allocator, targetBatchRows = 4096,
        coalesceFullPartition = true, reserve = bytes => bytes <= limit)
      try {
        val error = intercept[org.apache.spark.memory.SparkOutOfMemoryError] {
          (0 until 20).foreach { b =>
            val batch = buildSmallBatch(b * 4096, 4096)
            try full.append(batch) finally batch.close()
          }
        }
        error.getMessage should include("spark.sql.shuffle.partitions")
      } finally {
        full.close()
      }
    }
  }
  test("Constrained VRAM limit and small targetBatchRows complete query accurately via chunking/fallback", RequiresGpu) {
    val s = spark
    import s.implicits._

    val df = (1 to 20000).map(i => (i, i % 10, i.toDouble * 1.5)).toDF("id", "k", "v")
    val expected = withBoltEnabled(false) {
      val res = df.filter(col("id") > 100).select(col("id"), (col("v") + 1.0).as("v1"))
      res.collect()
      res
    }

    withSqlConf(
      BoltConf.ENABLED_KEY -> "true",
      BoltConf.TARGET_BATCH_ROWS_KEY -> "4096",
      BoltConf.VRAM_LIMIT_BYTES_KEY -> "1048576"
    ) {
      val actual = df.filter(col("id") > 100).select(col("id"), (col("v") + 1.0).as("v1"))
      checkAnswer(actual, expected)
    }
  }
}
