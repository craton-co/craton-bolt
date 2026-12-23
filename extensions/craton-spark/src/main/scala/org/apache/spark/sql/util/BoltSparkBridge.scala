// SPDX-License-Identifier: Apache-2.0
package org.apache.spark.sql.util

import org.apache.arrow.memory.BufferAllocator
import org.apache.arrow.vector.types.pojo.Schema
import org.apache.spark.{SparkConf, SparkContext, TaskContext}
import org.apache.spark.memory.TaskMemoryManager
import org.apache.spark.sql.{DataFrame, Dataset, SparkSession}
import org.apache.spark.sql.catalyst.plans.logical.LogicalPlan
import org.apache.spark.sql.types.StructType

/**
 * Package-level bridge exposing Spark {@code private[sql]} and {@code private[spark]}
 * internals cleanly to {@code ar.com.craton.spark} without reflection.
 */
object BoltSparkBridge {

  def rootAllocator: BufferAllocator = ArrowUtils.rootAllocator

  def toArrowSchema(schema: StructType, timeZoneId: String): Schema =
    ArrowUtils.toArrowSchema(
      schema,
      timeZoneId,
      errorOnDuplicatedFieldNames = true,
      largeVarTypes = false
    )

  def fromArrowSchema(schema: Schema): StructType =
    ArrowUtils.fromArrowSchema(schema)

  def taskMemoryManager(ctx: TaskContext): TaskMemoryManager = {
    require(ctx != null, "TaskContext must not be null")
    ctx.taskMemoryManager()
  }

  /** Returns SparkContext's live mutable {@link SparkConf} (unlike {@code sc.getConf}, which clones). */
  def sparkConf(sc: SparkContext): SparkConf = {
    require(sc != null, "SparkContext must not be null")
    sc.conf
  }

  def ofRows(spark: SparkSession, logicalPlan: LogicalPlan): DataFrame =
    Dataset.ofRows(spark, logicalPlan)
}
