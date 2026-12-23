// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.exec

import scala.collection.JavaConverters._

import org.apache.arrow.memory.BufferAllocator
import org.apache.arrow.vector._
import org.apache.arrow.vector.types.pojo.Schema
import org.apache.spark.memory.SparkOutOfMemoryError
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.execution.arrow.BoltArrowColumnWriter
import org.apache.spark.sql.execution.vectorized.{OffHeapColumnVector, OnHeapColumnVector, WritableColumnVector}
import org.apache.spark.sql.util.BoltSparkBridge
import org.apache.spark.sql.vectorized.{ArrowColumnVector, ColumnVector, ColumnarBatch}
import org.apache.spark.unsafe.Platform

import ar.com.craton.spark.rules.BoltSchema

/** `ArrowColumnVector` over a Bolt-owned Arrow vector (a Bolt result or a coalesced input). */
class BoltArrowColumnVector(val valueVector: ValueVector) extends ArrowColumnVector(valueVector)

/**
 * Accumulates Spark `ColumnarBatch`es into one Arrow `VectorSchemaRoot` for the Arrow
 * C Data Interface, up to `targetBatchRows` rows or `maxBatchBytes` bytes. With
 * `coalesceFullPartition` (Sort and non-partial aggregates) the whole partition is buffered.
 *
 * Columns are appended column by column: fixed-width columns (int, long, float, double,
 * date, timestamp) are bulk-copied, every other column goes through Spark's own Arrow
 * field writer. A batch that is already Arrow is adopted without copying.
 *
 * `reserve(totalBytes)` asks Spark's memory manager to cover the buffer. When it refuses,
 * a streaming coalescer dispatches what it has early; a full-partition coalescer cannot,
 * and fails the task with a clear `SparkOutOfMemoryError` instead of exhausting the executor.
 *
 * The returned root is owned by the coalescer and valid until `resetAfterConsume`.
 */
final class BoltBatchCoalescer(
    inputAttributes: Seq[Attribute],
    timeZoneId: String,
    allocator: BufferAllocator,
    targetBatchRows: Int,
    maxBatchBytes: Long = BoltBatchCoalescer.DefaultMaxBatchBytes,
    coalesceFullPartition: Boolean = false,
    reserve: Long => Boolean = _ => true)
    extends AutoCloseable {

  private val maxRows: Int = if (coalesceFullPartition) Int.MaxValue else math.max(1, targetBatchRows)
  private val maxBytes: Long = if (coalesceFullPartition) Long.MaxValue else math.max(1024L, maxBatchBytes)

  private val arrowSchema: Schema =
    BoltSparkBridge.toArrowSchema(BoltSchema.toUniqueArrowStructType(inputAttributes), timeZoneId)
  private val root: VectorSchemaRoot = VectorSchemaRoot.create(arrowSchema, allocator)
  private val columns: Array[ColumnAppender] = root.getFieldVectors.asScala.map(ColumnAppender(_)).toArray
  private var adoptedRoot: Option[VectorSchemaRoot] = None
  private var bufferedRows: Int = 0
  private var closed: Boolean = false

  def numBufferedRows: Int = adoptedRoot.map(_.getRowCount).getOrElse(bufferedRows)

  /** Appends `batch`; returns a root ready for dispatch when a threshold is reached. */
  def append(batch: ColumnarBatch): Option[VectorSchemaRoot] = {
    ensureOpen()
    val rows = batch.numRows()
    if (rows <= 0) return None

    if (bufferedRows == 0 && adoptedRoot.isEmpty) {
      tryAdopt(batch, rows).foreach { adopted =>
        val full = !reserve(bufferBytes(adopted))
        if (full && coalesceFullPartition) throw partitionTooLarge(bufferBytes(adopted))
        return if (full || (!coalesceFullPartition && rows >= maxRows)) Some(adopted) else None
      }
    }

    adoptedRoot.foreach { prev =>
      val prevBatch = new ColumnarBatch(
        prev.getFieldVectors.asScala.map(v => new BoltArrowColumnVector(v): ColumnVector).toArray, prev.getRowCount)
      appendColumns(prevBatch, prev.getRowCount)
      releaseAdoptedRoot()
    }
    appendColumns(batch, rows)

    val bytes = bufferBytes(root)
    if (!reserve(bytes)) {
      if (coalesceFullPartition) throw partitionTooLarge(bytes)
      Some(finish())
    } else if (!coalesceFullPartition && (bufferedRows >= maxRows || bytes >= maxBytes)) {
      Some(finish())
    } else {
      None
    }
  }

  /** Buffered rows as a root, or `None` if empty. */
  def flush(): Option[VectorSchemaRoot] = {
    ensureOpen()
    if (adoptedRoot.isDefined) adoptedRoot
    else if (bufferedRows == 0) None
    else Some(finish())
  }

  /** A zero-row root matching the input schema (scalar aggregates on empty partitions). */
  def emptyRoot(): VectorSchemaRoot = {
    ensureOpen()
    resetAfterConsume()
    finish()
  }

  /**
   * Drops the dispatched root's buffers so the coalescer can buffer the next rows. Buffers are
   * never reused in place: Bolt may return input columns zero-copy as output columns, and the
   * output batch is still being read while the next input is buffered.
   */
  def resetAfterConsume(): Unit = {
    if (!closed) {
      releaseAdoptedRoot()
      columns.foreach(_.reset())
      root.setRowCount(0)
      bufferedRows = 0
    }
  }

  private def appendColumns(batch: ColumnarBatch, rows: Int): Unit = {
    if (bufferedRows.toLong + rows > Int.MaxValue) {
      throw new SparkOutOfMemoryError(s"Bolt input partition exceeds ${Int.MaxValue} rows")
    }
    var c = 0
    while (c < columns.length) {
      columns(c).append(batch, c, bufferedRows, rows, maxRows)
      c += 1
    }
    bufferedRows += rows
  }

  private def finish(): VectorSchemaRoot = {
    columns.foreach(_.finish(bufferedRows))
    root.setRowCount(bufferedRows)
    root
  }

  private def partitionTooLarge(bytes: Long): SparkOutOfMemoryError =
    new SparkOutOfMemoryError(
      s"Bolt must buffer the whole partition ($bytes bytes so far) for this Sort/aggregate, but Spark " +
        "could not grant that much execution memory. Raise spark.sql.shuffle.partitions or executor memory, " +
        "or set spark.craton.bolt.enabled=false for this query.")

  /** Moves the batch's Arrow buffers into this coalescer when every column already matches the schema. */
  private def tryAdopt(batch: ColumnarBatch, rows: Int): Option[VectorSchemaRoot] = {
    val fields = arrowSchema.getFields
    if (batch.numCols() == 0 || batch.numCols() != fields.size()) return None
    val sources = (0 until batch.numCols()).map { i =>
      batch.column(i) match {
        case av: ArrowColumnVector =>
          av.getValueVector match {
            case fv: FieldVector
                if fv.getValueCount >= rows &&
                  fv.getField.getDictionary == null &&
                  fv.getField.getType == fields.get(i).getType =>
              fv
            case _ => return None
          }
        case _ => return None
      }
    }
    val transferred = new java.util.ArrayList[FieldVector](sources.size)
    try {
      sources.zipWithIndex.foreach { case (src, i) =>
        val tp = src.getTransferPair(fields.get(i).getName, allocator)
        tp.transfer()
        transferred.add(tp.getTo.asInstanceOf[FieldVector])
      }
      val adopted = new VectorSchemaRoot(fields, transferred, rows)
      adoptedRoot = Some(adopted)
      Some(adopted)
    } catch {
      case t: Throwable =>
        transferred.asScala.foreach(_.close())
        throw t
    }
  }

  private def releaseAdoptedRoot(): Unit = adoptedRoot.foreach { r =>
    try r.close() finally adoptedRoot = None
  }

  /** Allocated (not just used) Arrow memory of `r`: what the reservation must cover. */
  private def bufferBytes(r: VectorSchemaRoot): Long =
    r.getFieldVectors.asScala.iterator.map(BoltBatchCoalescer.allocatedBytes).sum

  private def ensureOpen(): Unit =
    if (closed) throw new IllegalStateException("BoltBatchCoalescer is already closed")

  override def close(): Unit = {
    if (!closed) {
      closed = true
      try releaseAdoptedRoot() finally root.close()
    }
  }
}

/** Appends one Spark column at a time into one Arrow vector of the coalescing root. */
private sealed trait ColumnAppender {
  def append(batch: ColumnarBatch, col: Int, start: Int, rows: Int, maxRows: Int): Unit
  def finish(rowCount: Int): Unit
  def reset(): Unit
}

private object ColumnAppender {
  def apply(vector: FieldVector): ColumnAppender = vector match {
    case v: IntVector => new FixedWidthAppender(v, 4, isLong = false, isFloat = false)
    case v: DateDayVector => new FixedWidthAppender(v, 4, isLong = false, isFloat = false)
    case v: BigIntVector => new FixedWidthAppender(v, 8, isLong = true, isFloat = false)
    case v: TimeStampMicroTZVector => new FixedWidthAppender(v, 8, isLong = true, isFloat = false)
    case v: Float4Vector => new FixedWidthAppender(v, 4, isLong = false, isFloat = true)
    case v: Float8Vector => new FixedWidthAppender(v, 8, isLong = true, isFloat = true)
    case other => new WriterAppender(other)
  }
}

/** Spark's Arrow field writer, one row of this column at a time. */
private final class WriterAppender(vector: FieldVector) extends ColumnAppender {
  private val writer = BoltArrowColumnWriter(vector)

  override def append(batch: ColumnarBatch, col: Int, start: Int, rows: Int, maxRows: Int): Unit = {
    var r = 0
    while (r < rows) {
      writer.write(batch.getRow(r), col)
      r += 1
    }
  }

  override def finish(rowCount: Int): Unit = writer.finish()

  override def reset(): Unit = {
    vector.clear()
    writer.reset()
  }
}

/**
 * Bulk copy into a 4- or 8-byte fixed-width vector: raw memory copy from Spark's
 * on/off-heap vectors (unless dictionary-encoded), element copy otherwise. Buffers are
 * dropped after every dispatch (see `resetAfterConsume`).
 */
private final class FixedWidthAppender(vector: BaseFixedWidthVector, width: Int, isLong: Boolean, isFloat: Boolean)
    extends ColumnAppender {

  override def append(batch: ColumnarBatch, col: Int, start: Int, rows: Int, maxRows: Int): Unit = {
    val src = batch.column(col)
    ensureCapacity(start, start + rows, maxRows)
    if (!bulkCopy(src, start, rows)) elementCopy(src, start, rows)
    setValidity(src, start, rows)
  }

  override def finish(rowCount: Int): Unit = vector.setValueCount(rowCount)

  override def reset(): Unit = vector.clear()

  private def ensureCapacity(existing: Int, required: Int, maxRows: Int): Unit = {
    if (existing == 0) {
      if (vector.getValueCapacity < required) {
        // Size for the expected batch once instead of doubling through many reallocations.
        val target = if (required > 1024 && maxRows >= 65536) math.min(maxRows, math.min(65536, required * 4)) else required
        vector.allocateNew(target)
      }
    } else {
      while (vector.getValueCapacity < required) vector.reAlloc()
    }
  }

  private def dataAddress(start: Int): Long = vector.getDataBuffer.memoryAddress() + start.toLong * width

  private def bulkCopy(src: ColumnVector, start: Int, rows: Int): Boolean = {
    val bytes = rows.toLong * width
    src match {
      // Dictionary-encoded vectors (Parquet lazy decoding) leave the value buffer unfilled.
      case w: WritableColumnVector if w.hasDictionary =>
        false
      case off: OffHeapColumnVector =>
        Platform.copyMemory(null, off.valuesNativeAddress(), null, dataAddress(start), bytes)
        true
      case on: OnHeapColumnVector =>
        (isLong, isFloat) match {
          case (false, false) => Platform.copyMemory(on.getInts(0, rows), Platform.INT_ARRAY_OFFSET, null, dataAddress(start), bytes)
          case (true, false) => Platform.copyMemory(on.getLongs(0, rows), Platform.LONG_ARRAY_OFFSET, null, dataAddress(start), bytes)
          case (false, true) => Platform.copyMemory(on.getFloats(0, rows), Platform.FLOAT_ARRAY_OFFSET, null, dataAddress(start), bytes)
          case (true, true) => Platform.copyMemory(on.getDoubles(0, rows), Platform.DOUBLE_ARRAY_OFFSET, null, dataAddress(start), bytes)
        }
        true
      case _ =>
        false
    }
  }

  private def elementCopy(src: ColumnVector, start: Int, rows: Int): Unit = {
    var r = 0
    val addr = dataAddress(start)
    while (r < rows) {
      if (!src.isNullAt(r)) {
        val at = addr + r.toLong * width
        (isLong, isFloat) match {
          case (false, false) => Platform.putInt(null, at, src.getInt(r))
          case (true, false) => Platform.putLong(null, at, src.getLong(r))
          case (false, true) => Platform.putFloat(null, at, src.getFloat(r))
          case (true, true) => Platform.putDouble(null, at, src.getDouble(r))
        }
      }
      r += 1
    }
  }

  private def setValidity(src: ColumnVector, start: Int, rows: Int): Unit = {
    val validity = vector.getValidityBuffer
    var r = 0
    // Align to a byte boundary, bulk-fill whole validity bytes, then finish bit by bit.
    while (r < rows && ((start + r) & 7) != 0) { BitVectorHelper.setBit(validity, start + r); r += 1 }
    val fullBytes = (rows - r) >> 3
    if (fullBytes > 0) {
      Platform.setMemory(validity.memoryAddress() + ((start + r) >> 3), 0xFF.toByte, fullBytes.toLong)
      r += fullBytes << 3
    }
    while (r < rows) { BitVectorHelper.setBit(validity, start + r); r += 1 }
    if (src.hasNull) {
      r = 0
      while (r < rows) {
        if (src.isNullAt(r)) BitVectorHelper.unsetBit(validity, start + r)
        r += 1
      }
    }
  }
}

object BoltBatchCoalescer {
  val DefaultMaxBatchBytes: Long = 128L * 1024L * 1024L

  /**
   * Allocated bytes of `v` read through plain buffer getters: `getBuffers` reports nothing
   * before `setValueCount`, and `getFieldBuffers` resets variable-width writer indexes
   * mid-write.
   */
  private def allocatedBytes(v: FieldVector): Long = v match {
    case f: BaseFixedWidthVector => f.getDataBuffer.capacity() + f.getValidityBuffer.capacity()
    case w: BaseVariableWidthVector =>
      w.getDataBuffer.capacity() + w.getOffsetBuffer.capacity() + w.getValidityBuffer.capacity()
    case other => other.getBufferSizeFor(other.getValueCapacity).toLong
  }
}
