// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.exec


import org.apache.spark.TaskContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, SortOrder}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.execution.exchange.BroadcastExchangeLike
import org.apache.spark.sql.execution.metric.{SQLMetric, SQLMetrics}
import org.apache.spark.sql.vectorized.ColumnarBatch

import ar.com.craton.spark.BoltConf
import ar.com.craton.spark.rules.BoltPlanEmitter.FusedSubtree

/**
 * Columnar physical operator running a fused subtree of Spark operators on Craton Bolt.
 *
 * Has one streaming columnar child plus optional broadcast build children (for
 * `BroadcastHashJoinExec`), preserves `output`, `outputPartitioning` and
 * `outputOrdering`, and publishes Bolt PTX/PCIe metrics to the Spark SQL UI.
 */
case class BoltFusedExec(
    streamChild: SparkPlan,
    buildChildren: Seq[SparkPlan],
    fusedStage: FusedSubtree,
    boltPayload: String,
    targetBatchRows: Int,
    requiresFullPartition: Boolean,
    requiresSingleRowOnEmpty: Boolean,
    preservedOutput: Seq[Attribute],
    preservedPartitioning: Partitioning,
    preservedOrdering: Seq[SortOrder])
    extends SparkPlan
    with Logging {

  private val sessionTimeZoneId: String = conf.sessionLocalTimeZone
  private val residentScanPartitions: Int = BoltConf.residentScanPartitions(conf)

  override def children: Seq[SparkPlan] = streamChild +: buildChildren

  override def output: Seq[Attribute] = preservedOutput

  override def outputPartitioning: Partitioning = preservedPartitioning

  override def outputOrdering: Seq[SortOrder] = preservedOrdering

  override def supportsColumnar: Boolean = true

  override lazy val metrics: Map[String, SQLMetric] = Map(
    "gpuCompileTimeNs" -> SQLMetrics.createNanoTimingMetric(sparkContext, "Bolt GPU compile time"),
    "gpuKernelTimeNs" -> SQLMetrics.createNanoTimingMetric(sparkContext, "Bolt GPU kernel time"),
    "pcieTransferBytes" -> SQLMetrics.createSizeMetric(sparkContext, "Bolt PCIe transfer bytes"),
    "kernelCacheHits" -> SQLMetrics.createMetric(sparkContext, "Bolt kernel cache hits"),
    "hostFallbacks" -> SQLMetrics.createMetric(sparkContext, "Bolt host fallbacks"),
    "numInputRows" -> SQLMetrics.createMetric(sparkContext, "number of input rows"),
    "numOutputRows" -> SQLMetrics.createMetric(sparkContext, "number of output rows"),
    "broadcastUploads" -> SQLMetrics.createMetric(sparkContext, "Bolt broadcast uploads"))

  override protected def doExecute(): RDD[InternalRow] = {
    throw new UnsupportedOperationException(
      "BoltFusedExec supports columnar execution only; ColumnarToRowExec must wrap it for row consumers")
  }

  override protected def doExecuteColumnar(): RDD[ColumnarBatch] = {
    val builds: Seq[(Broadcast[Any], Seq[Attribute])] = buildChildren.map {
      case bx: BroadcastExchangeLike => (bx.executeBroadcast[Any](), bx.output)
      case bqs: BroadcastQueryStageExec => (bqs.executeBroadcast[Any](), bqs.output)
      case other =>
        throw new IllegalStateException(
          s"Expected BroadcastExchangeLike or BroadcastQueryStageExec build child in BoltFusedExec, got ${other.nodeName}")
    }

    val streamAttrs = streamChild.output
    val tz = sessionTimeZoneId
    val payload = boltPayload
    val batchRows = targetBatchRows
    val fullPartition = requiresFullPartition
    val singleRowOnEmpty = requiresSingleRowOnEmpty
    val taskMetrics = metrics
    val outputTypes = preservedOutput.map(_.dataType)
    val scanPartitions = residentScanPartitions

    streamChild match {
      case BoltGpuScanExec(residentTable, _) =>
        // shortcut: executeResidentPlanFfi does not take a partition slice yet, so keep partitions=1 for exact results until native slicing is wired.
        if (scanPartitions > 1) {
          logWarning(
            s"${BoltConf.RESIDENT_SCAN_PARTITIONS_KEY}=$scanPartitions requested for resident table '$residentTable', " +
              "but native executeResidentPlanFfi does not yet partition-slice; each partition runs the full resident query.")
        }
        sparkContext.parallelize(0 until scanPartitions, scanPartitions).mapPartitions { _ =>
          val ids = BoltFusedExec.acquireBroadcasts(builds, tz, taskMetrics)
          Option(TaskContext.get()).foreach(_.addTaskCompletionListener[Unit](_ => BoltBroadcastRegistry.releaseAll(ids)))
          BoltGpuTableCache.executeResidentBatch(
            residentTable, payload, ids, BoltFusedExec.recordStats(taskMetrics, _), outputTypes)
        }

      case _ =>
        // InsertTransitions guarantees a columnar child under a columnar operator.
        streamChild.executeColumnar().mapPartitions { batchIter =>
          val ids = BoltFusedExec.acquireBroadcasts(builds, tz, taskMetrics)
          try {
            new BoltBatchIterator(
              inputIter = batchIter,
              inputAttributes = streamAttrs,
              timeZoneId = tz,
              boltPayload = payload,
              broadcastIds = ids,
              targetBatchRows = batchRows,
              coalesceFullPartition = fullPartition,
              requiresSingleRowOnEmpty = singleRowOnEmpty,
              metrics = taskMetrics,
              onCloseHook = () => BoltBroadcastRegistry.releaseAll(ids),
              expectedOutput = outputTypes)
          } catch {
            case t: Throwable =>
              BoltBroadcastRegistry.releaseAll(ids)
              throw t
          }
        }
    }
  }

  override protected def withNewChildrenInternal(newChildren: IndexedSeq[SparkPlan]): BoltFusedExec = {
    require(newChildren.nonEmpty, "BoltFusedExec requires at least 1 streaming child")
    copy(streamChild = newChildren.head, buildChildren = newChildren.tail)
  }

  /**
   * `fusedStage` holds the original Spark operators, and the payload may embed expression
   * ids in collision-free column names (`sum__id1420`); Spark's canonicalization normalizes
   * neither. Drop the stage and renumber the ids by first appearance, or identical
   * subtrees never share an exchange.
   */
  override protected def doCanonicalize(): SparkPlan = {
    val ids = scala.collection.mutable.LinkedHashMap.empty[String, Int]
    val payload = BoltFusedExec.ExprIdSuffix.replaceAllIn(boltPayload, m =>
      s"__id${ids.getOrElseUpdate(m.group(1), ids.size)}")
    super.doCanonicalize().asInstanceOf[BoltFusedExec].copy(fusedStage = null, boltPayload = payload)
  }

  override def simpleString(maxFields: Int): String = {
    val preview = if (boltPayload.length <= 120) boltPayload else boltPayload.take(117) + "..."
    val kind = Option(fusedStage).map(_.getClass.getSimpleName.stripSuffix("$")).getOrElse("canonical")
    s"BoltFusedExec [$kind] ($preview)"
  }
}

object BoltFusedExec extends Logging {

  /** Expression-id suffix of `BoltSchema.uniqueColName`. */
  private val ExprIdSuffix = "__id(\\d+)".r

  /** Adds one `executePlanFfi` stats array (`[compileNs, kernelNs, pcieBytes, cacheHits, hostFallbacks, rowsIn, rowsOut, tier]`). */
  private[exec] def recordStats(metrics: Map[String, SQLMetric], stats: Array[Long]): Unit = {
    if (stats == null || stats.length < 7) return
    Seq("gpuCompileTimeNs", "gpuKernelTimeNs", "pcieTransferBytes", "kernelCacheHits", "hostFallbacks",
      "numInputRows", "numOutputRows").zipWithIndex.foreach { case (name, i) => metrics.get(name).foreach(_.add(stats(i))) }
  }

  private[exec] def acquireBroadcasts(
      builds: Seq[(Broadcast[Any], Seq[Attribute])],
      timeZoneId: String,
      metrics: Map[String, SQLMetric]): Array[Long] = {
    val (ids, uploads) = BoltBroadcastRegistry.acquireAll(builds, timeZoneId)
    metrics.get("broadcastUploads").foreach(_.add(uploads.toLong))
    ids
  }
}