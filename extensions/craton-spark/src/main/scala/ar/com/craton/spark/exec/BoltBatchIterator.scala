// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.exec

import scala.collection.JavaConverters._

import org.apache.arrow.c.{ArrowArray, ArrowSchema, Data}
import org.apache.arrow.memory.BufferAllocator
import org.apache.arrow.vector.{FieldVector, VectorSchemaRoot}
import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.util.BoltSparkBridge
import org.apache.spark.sql.vectorized.{ColumnVector, ColumnarBatch}

import ar.com.craton.spark.jni.{ArrowFfi, BoltJniBridge}
import ar.com.craton.spark.memory.BoltMemoryConsumer
import ar.com.craton.spark.rules.BoltPlanEmitter

/**
 * Task-scoped iterator driving:
 *   upstream `ColumnarBatch` -> `BoltBatchCoalescer` -> Arrow C Data Interface
 *   -> `BoltJniBridge.executePlanFfi` -> `ColumnarBatch` backed by `BoltArrowColumnVector`.
 *
 * Registers a `TaskContext` completion listener (when inside a Spark task) so
 * all off-heap Arrow C structs, `VectorSchemaRoot`s, and child `BufferAllocator`s
 * are deterministically freed even on task cancellation or exception.
 */
final class BoltBatchIterator(
    inputIter: Iterator[ColumnarBatch],
    inputAttributes: Seq[Attribute],
    timeZoneId: String,
    boltPayload: String,
    broadcastIds: Array[Long],
    targetBatchRows: Int,
    coalesceFullPartition: Boolean,
    requiresSingleRowOnEmpty: Boolean,
    metrics: Map[String, SQLMetric],
    onCloseHook: () => Unit = () => (),
    expectedOutput: Seq[DataType])
    extends Iterator[ColumnarBatch]
    with AutoCloseable
    with Logging {

  private val taskCtxOpt: Option[TaskContext] = Option(TaskContext.get())
  private val allocatorName =
    s"bolt-exec-task-${taskCtxOpt.map(_.taskAttemptId()).getOrElse(0L)}"

  private val memoryConsumerOpt: Option[BoltMemoryConsumer] =
    taskCtxOpt
      .flatMap(ctx => Option(BoltSparkBridge.taskMemoryManager(ctx)))
      .map(tmm => new BoltMemoryConsumer(tmm))

  // Create task-scoped child allocator with clean fallback when TaskContext is null (unit tests).
  private val allocator: BufferAllocator =
    BoltSparkBridge.rootAllocator.newChildAllocator(allocatorName, 0L, Long.MaxValue)

  private val coalescer = new BoltBatchCoalescer(
    inputAttributes = inputAttributes,
    timeZoneId = timeZoneId,
    allocator = allocator,
    targetBatchRows = targetBatchRows,
    coalesceFullPartition = coalesceFullPartition,
    reserve = bytes => memoryConsumerOpt.forall(_.reserve(bytes)))

  /** Result root behind the batch last returned; freed before the next one is produced. */
  private var lastOutputRoot: VectorSchemaRoot = null
  private var nextBatch: Option[ColumnarBatch] = None
  private var inputExhausted: Boolean = false
  private var anyInputRowSeen: Boolean = false
  private var emptyScalarEmitted: Boolean = false
  private var closed: Boolean = false

  taskCtxOpt.foreach(_.addTaskCompletionListener[Unit](_ => close()))

  override def hasNext: Boolean = {
    if (closed) return false
    if (nextBatch.isDefined) return true
    nextBatch = fetchNextNonEmptyBatch()
    if (nextBatch.isEmpty) {
      close()
      false
    } else {
      true
    }
  }

  override def next(): ColumnarBatch = {
    if (!hasNext) {
      throw new NoSuchElementException("BoltBatchIterator has no more batches")
    }
    val res = nextBatch.get
    nextBatch = None
    res
  }

  private def releaseLastOutputRoot(): Unit = {
    closeQuietly(lastOutputRoot)
    lastOutputRoot = null
  }

  private def fetchNextNonEmptyBatch(): Option[ColumnarBatch] = {
    // Release any previously yielded batch's Arrow buffers before producing the next one
    // so off-heap memory stays bounded to one batch even if downstream doesn't call batch.close().
    releaseLastOutputRoot()
    while (!closed) {
      // 1. Drain upstream batches until coalescer emits a root or input ends.
      var readyRoot: Option[VectorSchemaRoot] = None
      while (readyRoot.isEmpty && !inputExhausted) {
        if (inputIter.hasNext) {
          val inBatch = inputIter.next()
          if (inBatch.numRows() > 0) {
            anyInputRowSeen = true
            readyRoot = coalescer.append(inBatch)
          }
        } else {
          inputExhausted = true
          readyRoot = coalescer.flush()
        }
      }

      // 2. If partition had 0 rows but operator is a scalar aggregate, execute once on 0-row root.
      if (readyRoot.isEmpty && inputExhausted && !anyInputRowSeen &&
        requiresSingleRowOnEmpty && !emptyScalarEmitted) {
        emptyScalarEmitted = true
        readyRoot = Some(coalescer.emptyRoot())
      }

      readyRoot match {
        case None =>
          return None
        case Some(root) =>
          val outBatch = executeRootOnBolt(root)
          if (outBatch.numRows() > 0) {
            return Some(outBatch)
          } else {
            outBatch.close()
          }
      }
    }
    None
  }

  private def executeRootOnBolt(inputRoot: VectorSchemaRoot): ColumnarBatch = {
    val inArray = ArrowArray.allocateNew(allocator)
    val inSchema = ArrowSchema.allocateNew(allocator)
    val outArray = ArrowArray.allocateNew(allocator)
    val outSchema = ArrowSchema.allocateNew(allocator)

    var outImported = false
    try {
      ar.com.craton.spark.BoltSparkPlugin.ensureExecutorInitialized()
      Data.exportVectorSchemaRoot(allocator, inputRoot, null, inArray, inSchema)

      val stats = BoltJniBridge.executePlanFfi(
        inArray.memoryAddress(),
        inSchema.memoryAddress(),
        boltPayload,
        BoltPlanEmitter.DefaultInputTableName,
        broadcastIds,
        outArray.memoryAddress(),
        outSchema.memoryAddress())

      coalescer.resetAfterConsume()
      memoryConsumerOpt.foreach(_.releaseAll())
      BoltFusedExec.recordStats(metrics, stats)

      outImported = true
      val outputRoot = Data.importVectorSchemaRoot(allocator, outArray, outSchema, null)
      if (outputRoot.getRowCount == 0) {
        closeQuietly(outputRoot)
        return new ColumnarBatch(Array.empty[ColumnVector], 0)
      }
      lastOutputRoot = outputRoot
      BoltOutput.toColumnarBatch(outputRoot, expectedOutput)
    } finally {
      closeQuietly(inSchema)
      closeQuietly(() => ArrowFfi.closeExported(inArray))
      closeQuietly(outSchema)
      closeQuietly(if (outImported) outArray else () => ArrowFfi.closeExported(outArray))
    }
  }

  private def closeQuietly(c: AutoCloseable): Unit = {
    if (c != null) {
      try {
        c.close()
      } catch {
        case t: Throwable =>
          logWarning(s"Ignoring cleanup exception in BoltBatchIterator: ${t.getMessage}", t)
      }
    }
  }

  override def close(): Unit = {
    if (!closed) {
      closed = true
      try {
        nextBatch.foreach(b => closeQuietly(b))
        nextBatch = None
        coalescer.close()
        releaseLastOutputRoot()
      } finally {
        try {
          memoryConsumerOpt.foreach(_.releaseAll())
        } finally {
          try {
            onCloseHook()
          } finally {
            closeQuietly(allocator)
          }
        }
      }
    }
  }
}
