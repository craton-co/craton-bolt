// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.memory

import java.util.Objects

import org.apache.spark.memory.{MemoryConsumer, TaskMemoryManager}

/**
 * Accounts the Arrow staging buffer of one Bolt task against Spark's execution
 * memory, in the pool Spark itself uses for execution (on- or off-heap), so other
 * operators spill instead of the executor running out of memory.
 */
class BoltMemoryConsumer(taskMemoryManager: TaskMemoryManager)
    extends MemoryConsumer(
      Objects.requireNonNull(taskMemoryManager, "taskMemoryManager must not be null"),
      taskMemoryManager.getTungstenMemoryMode) {

  /** Grows the reservation to cover `bytes` in total; `false` (holding no extra) when Spark cannot grant it. */
  def reserve(bytes: Long): Boolean = {
    val missing = bytes - getUsed
    if (missing <= 0L) {
      true
    } else {
      val granted = acquireMemory(missing)
      if (granted >= missing) {
        true
      } else {
        if (granted > 0L) freeMemory(granted)
        false
      }
    }
  }

  def releaseAll(): Unit = {
    val used = getUsed
    if (used > 0L) freeMemory(used)
  }

  /** Buffered rows are the pending input of one Bolt call; they cannot be written out. */
  override def spill(size: Long, trigger: MemoryConsumer): Long = 0L
}
