// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.exec

import scala.collection.mutable

import org.apache.arrow.c.{ArrowArray, ArrowSchema, Data}
import org.apache.arrow.memory.BufferAllocator
import org.apache.arrow.vector.VectorSchemaRoot
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.execution.BoltBroadcastBridge
import org.apache.spark.sql.execution.arrow.ArrowWriter
import org.apache.spark.sql.util.BoltSparkBridge

import ar.com.craton.spark.BoltSparkPlugin
import ar.com.craton.spark.jni.{ArrowFfi, BoltJniBridge}
import ar.com.craton.spark.rules.BoltSchema

/**
 * Executor-wide registry of Spark broadcast tables uploaded to Bolt.
 *
 * A broadcast is encoded and registered once per executor. While tasks hold it,
 * it stays registered; when the last task lets go it moves to a small idle LRU,
 * so the next task of the same join (or the next stage reusing the broadcast)
 * finds it already registered instead of re-encoding every build row.
 */
private[spark] object BoltBroadcastRegistry extends Logging {

  // shortcut: fixed count of idle broadcasts kept registered; make it a byte budget if broadcasts grow large.
  private val MaxIdleBroadcasts = 8

  /** Guarded by `lock`; `allocator` is set once while the entry's own monitor is held. */
  private final class Entry {
    var refCount = 0
    @volatile var allocator: BufferAllocator = _
  }

  private val lock = new Object
  private val entries = mutable.HashMap.empty[Long, Entry]
  /** Ids with refCount 0, least recently released first. */
  private val idle = mutable.LinkedHashSet.empty[Long]

  /**
   * Acquires every build-side broadcast for one task and returns their ids plus how
   * many had to be uploaded; on failure releases the ones already held.
   */
  def acquireAll(builds: Seq[(Broadcast[Any], Seq[Attribute])], timeZoneId: String): (Array[Long], Int) = {
    val acquired = mutable.ArrayBuffer.empty[Long]
    var uploads = 0
    try {
      builds.foreach { case (bc, attrs) =>
        if (acquire(bc.id, BoltBroadcastBridge.buildRows(bc.value), attrs, timeZoneId)) uploads += 1
        acquired += bc.id
      }
      (acquired.toArray, uploads)
    } catch {
      case t: Throwable =>
        releaseAll(acquired.toArray)
        throw t
    }
  }

  def releaseAll(ids: Array[Long]): Unit = ids.foreach(release)

  /** `true` when this call uploaded the broadcast (it was not registered yet). */
  private def acquire(id: Long, rows: => Array[InternalRow], attrs: Seq[Attribute], tz: String): Boolean = {
    val entry = lock.synchronized {
      val e = entries.getOrElseUpdate(id, new Entry)
      e.refCount += 1
      idle.remove(id)
      e
    }
    try {
      entry.synchronized {
        if (entry.allocator == null) {
          entry.allocator = exportAndRegister(id, rows, attrs, tz)
          true
        } else {
          false
        }
      }
    } catch {
      case t: Throwable =>
        release(id)
        throw t
    }
  }

  private def release(id: Long): Unit = {
    val evicted = lock.synchronized {
      entries.get(id) match {
        case None => Nil
        case Some(e) =>
          e.refCount -= 1
          if (e.refCount > 0) {
            Nil
          } else if (e.allocator == null) {
            entries.remove(id) // upload failed; nothing registered
            Nil
          } else {
            idle.add(id)
            val excess = idle.size - MaxIdleBroadcasts
            val victims = idle.take(math.max(0, excess)).toList
            victims.map { v => idle.remove(v); v -> entries.remove(v).get }
          }
      }
    }
    // Victims have refCount 0 and are out of the map, so no task can reach them any more.
    evicted.foreach { case (v, e) => unregister(v, e) }
  }

  private def unregister(id: Long, entry: Entry): Unit = {
    try BoltJniBridge.unregisterBroadcastBatch(id)
    catch { case t: Throwable => logWarning(s"Failed to unregister broadcast $id: ${t.getMessage}", t) }
    finally closeQuietly(id, entry)
  }

  private def closeQuietly(id: Long, entry: Entry): Unit = {
    val alloc = entry.allocator
    entry.allocator = null
    if (alloc != null) {
      try alloc.close()
      catch { case t: Throwable => logWarning(s"Failed to close broadcast allocator $id: ${t.getMessage}", t) }
    }
  }

  /** Encodes `rows` as one Arrow batch and registers it natively; the allocator backs it until unregistered. */
  private def exportAndRegister(id: Long, rows: Array[InternalRow], attrs: Seq[Attribute], tz: String): BufferAllocator = {
    BoltSparkPlugin.ensureExecutorInitialized()
    val allocator = BoltSparkBridge.rootAllocator.newChildAllocator(s"bolt-broadcast-$id", 0L, Long.MaxValue)
    var succeeded = false
    try {
      val root = VectorSchemaRoot.create(
        BoltSparkBridge.toArrowSchema(BoltSchema.toUniqueArrowStructType(attrs), tz), allocator)
      val inArray = ArrowArray.allocateNew(allocator)
      val inSchema = ArrowSchema.allocateNew(allocator)
      try {
        val writer = ArrowWriter.create(root)
        rows.foreach(writer.write)
        writer.finish()
        root.setRowCount(rows.length)
        Data.exportVectorSchemaRoot(allocator, root, null, inArray, inSchema)
        BoltJniBridge.registerBroadcastBatchFfi(id, inArray.memoryAddress(), inSchema.memoryAddress())
        succeeded = true
        allocator
      } finally {
        try inSchema.close()
        finally try ArrowFfi.closeExported(inArray)
        finally root.close()
      }
    } finally {
      if (!succeeded) allocator.close()
    }
  }

  /** Executor shutdown: native state is already gone, so only the JVM allocators are freed. */
  def clear(): Unit = {
    val all = lock.synchronized {
      val snapshot = entries.toList
      entries.clear()
      idle.clear()
      snapshot
    }
    all.foreach { case (id, e) => closeQuietly(id, e) }
  }
}
