// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.exec

import java.util.concurrent.ConcurrentHashMap
import scala.collection.JavaConverters._

import org.apache.arrow.c.{ArrowArray, ArrowSchema, Data}
import org.apache.arrow.memory.BufferAllocator
import org.apache.arrow.vector.VectorSchemaRoot
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference}
import org.apache.spark.sql.catalyst.plans.logical.{LeafNode, Statistics}
import org.apache.spark.sql.catalyst.plans.physical.{Partitioning, SinglePartition}
import org.apache.spark.sql.execution.{LeafExecNode, RowToColumnarExec, SparkPlan, SparkStrategy}
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.util.BoltSparkBridge
import org.apache.spark.sql.vectorized.{ColumnVector, ColumnarBatch}

import ar.com.craton.spark.BoltSparkPlugin
import ar.com.craton.spark.jni.{ArrowFfi, BoltJniBridge}
import ar.com.craton.spark.rules.BoltSchema

/**
 * Logical leaf node representing a table pre-loaded into GPU VRAM via
 * `BoltJniBridge.registerResidentTableFfi`.
 */
case class BoltGpuTableLogical(
    tableName: String,
    output: Seq[AttributeReference],
    rowCount: Long)
    extends LeafNode {

  override def computeStats(): Statistics =
    Statistics(sizeInBytes = BigInt(math.max(1L, rowCount * 32L)), rowCount = Some(BigInt(rowCount)))
}

/**
 * Physical scan over an in-VRAM resident Bolt `GpuTable`.
 *
 * Declares `SinglePartition` output partitioning so Spark's `EnsureRequirements`
 * eliminates shuffle `Exchange` operators and plans single-stage `Complete`
 * aggregations directly on top of the resident GPU table.
 */
case class BoltGpuScanExec(
    tableName: String,
    output: Seq[Attribute])
    extends LeafExecNode {

  override def supportsColumnar: Boolean = true

  override def outputPartitioning: Partitioning = SinglePartition

  override protected def doExecute(): RDD[InternalRow] =
    throw new UnsupportedOperationException("BoltGpuScanExec is columnar-only")

  override protected def doExecuteColumnar(): RDD[ColumnarBatch] = {
    val localTable = tableName
    val outputTypes = output.map(_.dataType)
    val colNames = BoltSchema.colNames(output)
    val selectList = output.map(a => s""""${colNames(a.exprId).replace("\"", "\"\"")}"""").mkString(", ")
    val sql = s"""SELECT $selectList FROM "__input_0""""
    sparkContext.parallelize(Seq(0), 1).mapPartitions { _ =>
      BoltGpuTableCache.executeResidentBatch(localTable, sql, Array.emptyLongArray, expectedOutput = outputTypes)
    }
  }
}

/** Planner strategy lowering `BoltGpuTableLogical` into `BoltGpuScanExec`. */
object BoltGpuScanStrategy extends SparkStrategy {
  override def apply(plan: org.apache.spark.sql.catalyst.plans.logical.LogicalPlan): Seq[SparkPlan] =
    plan match {
      case BoltGpuTableLogical(tableName, output, _) =>
        Seq(BoltGpuScanExec(tableName, output))
      case _ =>
        Nil
    }
}

/**
 * Helper for caching Spark `DataFrame`s directly in Bolt GPU VRAM in Arrow
 * format so subsequent queries execute with zero PCIe H2D upload and zero shuffle.
 */
object BoltGpuTableCache {

  /**
   * Materializes `df` as an Arrow batch, uploads it once into Bolt GPU VRAM under
   * `tableName`, and returns a `DataFrame` backed by `BoltGpuScanExec`.
   */
  def cacheDataFrame(spark: SparkSession, df: DataFrame, tableName: String): DataFrame = {
    requireLocalMode(spark.sparkContext)

    val singlePartPlan = df.coalesce(1).queryExecution.executedPlan
    val columnarPlan: SparkPlan =
      if (singlePartPlan.supportsColumnar) singlePartPlan
      else RowToColumnarExec(singlePartPlan)

    val attrs = columnarPlan.output
    val tz = spark.conf.get("spark.sql.session.timeZone", "UTC")
    val localTable = tableName

    val rowCounts = columnarPlan.executeColumnar().mapPartitions { iter =>
      BoltSparkPlugin.ensureExecutorInitialized()
      val allocator = BoltSparkBridge.rootAllocator.newChildAllocator(s"bolt-cache-$localTable", 0L, Long.MaxValue)
      val coalescer = new BoltBatchCoalescer(
        inputAttributes = attrs,
        timeZoneId = tz,
        allocator = allocator,
        targetBatchRows = Int.MaxValue,
        coalesceFullPartition = true)
      val inArray = ArrowArray.allocateNew(allocator)
      val inSchema = ArrowSchema.allocateNew(allocator)
      var root: VectorSchemaRoot = null
      try {
        while (iter.hasNext) {
          coalescer.append(iter.next())
        }
        root = coalescer.flush().getOrElse(coalescer.emptyRoot())
        val rows = root.getRowCount.toLong
        Data.exportVectorSchemaRoot(allocator, root, null, inArray, inSchema)
        BoltJniBridge.registerResidentTableFfi(
          localTable,
          inArray.memoryAddress(),
          inSchema.memoryAddress())
        Iterator.single(rows)
      } finally {
        if (root != null) root.close()
        inSchema.close()
        ArrowFfi.closeExported(inArray)
        coalescer.close()
        allocator.close()
      }
    }.collect()

    val totalRows = rowCounts.sum
    val refAttrs = attrs.map { a =>
      AttributeReference(a.name, a.dataType, a.nullable, a.metadata)(a.exprId, a.qualifier)
    }
    BoltSparkBridge.ofRows(spark, BoltGpuTableLogical(tableName, refAttrs, totalRows))
  }

  /** Releases a previously cached resident GPU table from Bolt VRAM. */
  def uncacheTable(tableName: String): Unit = {
    SparkSession.getActiveSession.foreach(s => requireLocalMode(s.sparkContext))
    BoltSparkPlugin.ensureExecutorInitialized()
    BoltJniBridge.unregisterResidentTable(tableName)
  }

  /**
   * The resident table lives in one executor's VRAM, and Spark cannot pin later scan
   * tasks to that executor, so the cache is only correct when driver and executor
   * share one JVM.
   */
  private def requireLocalMode(sc: org.apache.spark.SparkContext): Unit =
    require(sc.isLocal, "BoltGpuTableCache works only in Spark local mode (master local[*])")

  private[exec] def executeResidentBatch(
      tableName: String,
      sqlOrPlan: String,
      broadcastIds: Array[Long],
      onStats: Array[Long] => Unit = _ => (),
      expectedOutput: Seq[DataType]): Iterator[ColumnarBatch] = {
    val allocator = BoltSparkBridge.rootAllocator.newChildAllocator(s"bolt-res-$tableName", 0L, Long.MaxValue)
    val outArray = ArrowArray.allocateNew(allocator)
    val outSchema = ArrowSchema.allocateNew(allocator)
    var root: VectorSchemaRoot = null
    var outImported = false
    try {
      BoltSparkPlugin.ensureExecutorInitialized()
      val stats = BoltJniBridge.executeResidentPlanFfi(
        tableName,
        sqlOrPlan,
        broadcastIds,
        outArray.memoryAddress(),
        outSchema.memoryAddress())
      onStats(stats)
      outImported = true
      root = Data.importVectorSchemaRoot(allocator, outArray, outSchema, null)
    } catch {
      case t: Throwable =>
        if (root != null) {
          try { root.close() } catch { case _: Throwable => }
        }
        try { allocator.close() } catch { case _: Throwable => }
        throw t
    } finally {
      outSchema.close()
      if (outImported) outArray.close() else ArrowFfi.closeExported(outArray)
    }

    if (root == null || root.getRowCount == 0) {
      if (root != null) root.close()
      allocator.close()
      Iterator.empty
    } else {
      val capturedRoot = root
      var closed = false
      def closeResources(): Unit = {
        if (!closed) {
          closed = true
          try { capturedRoot.close() } finally { allocator.close() }
        }
      }
      val taskCtx = org.apache.spark.TaskContext.get()
      Option(taskCtx).foreach(_.addTaskCompletionListener[Unit](_ => closeResources()))
      val batch = BoltOutput.toColumnarBatch(capturedRoot, expectedOutput)
      new Iterator[ColumnarBatch] {
        private var yielded = false
        override def hasNext: Boolean = {
          if (yielded) {
            // Inside a Spark task, TaskCompletionListener releases the allocator after
            // downstream operators (e.g. BoltBatchCoalescer) release transferred buffers.
            if (taskCtx == null) {
              closeResources()
            }
            false
          } else {
            true
          }
        }
        override def next(): ColumnarBatch = {
          if (!hasNext) throw new NoSuchElementException("Empty resident batch iterator")
          yielded = true
          batch
        }
      }
    }
  }
}
