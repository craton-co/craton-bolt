// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.rules

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.aggregate.{Complete, Final, Partial}
import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution._
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, BroadcastExchangeLike, ReusedExchangeExec}
import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec

import ar.com.craton.spark.BoltConf
import ar.com.craton.spark.exec.BoltFusedExec
import ar.com.craton.spark.rules.BoltPlanEmitter._

/**
 * Catalyst columnar rule that fuses contiguous SparkPlan operators into
 * `BoltFusedExec` when [[BoltValidator.admit]] accepts the fused stage.
 */
case class BoltColumnarRule(session: SparkSession) extends ColumnarRule {

  /** Session settings read once per planning pass. */
  private case class Settings(allowHybrid: Boolean, targetBatchRows: Int, logFallback: Boolean)

  override def preColumnarTransitions: Rule[SparkPlan] = new Rule[SparkPlan] {
    override def apply(plan: SparkPlan): SparkPlan = {
      val conf = session.sessionState.conf
      if (!BoltConf.isEnabled(conf)) return plan
      implicit val settings: Settings =
        Settings(BoltConf.allowHybrid(conf), BoltConf.targetBatchRows(conf), BoltConf.fallbackLog(conf))
      plan.transformUp {
        case f: FilterExec => tryFuseUnary(f, f.child)
        case p: ProjectExec => tryFuseUnary(p, p.child)
        case agg: HashAggregateExec => tryFuseAggregate(agg)
        case s: SortExec => tryFuseSort(s)
        case bhj: BroadcastHashJoinExec => tryFuseBroadcastJoin(bhj)
      }
    }
  }

  override def postColumnarTransitions: Rule[SparkPlan] = new Rule[SparkPlan] {
    override def apply(plan: SparkPlan): SparkPlan = {
      if (!BoltConf.isEnabled(session.sessionState.conf)) return plan
      // Spark's InsertTransitions wraps non-columnar BroadcastExchangeLike children
      // of BoltFusedExec in RowToColumnarExec. Broadcast children are consumed via
      // executeBroadcast(), not executeColumnar(), so strip that transition wrapper.
      plan.transformUp {
        case fused: BoltFusedExec if fused.buildChildren.nonEmpty =>
          val unwrappedBuilds = fused.buildChildren.map {
            case RowToColumnarExec(b: BroadcastExchangeLike) => b
            case RowToColumnarExec(r: ReusedExchangeExec) => r
            case RowToColumnarExec(bqs: BroadcastQueryStageExec) => bqs
            case other => other
          }
          if (unwrappedBuilds != fused.buildChildren) fused.copy(buildChildren = unwrappedBuilds) else fused
      }
    }
  }

  /** Replaces `original` by a `BoltFusedExec` running `stage` when Bolt admits it. */
  private def fuse(
      original: SparkPlan,
      stage: FusedSubtree,
      streamChild: SparkPlan,
      buildChildren: Seq[SparkPlan] = Nil,
      requiresFullPartition: Boolean = false,
      requiresSingleRowOnEmpty: Boolean = false)(implicit s: Settings): SparkPlan =
    BoltValidator.admit(stage, s.allowHybrid, s.logFallback) match {
      case Left(_) => original
      case Right(payload) =>
        BoltFusedExec(
          streamChild = streamChild,
          buildChildren = buildChildren,
          fusedStage = stage,
          boltPayload = payload,
          targetBatchRows = s.targetBatchRows,
          requiresFullPartition = requiresFullPartition,
          requiresSingleRowOnEmpty = requiresSingleRowOnEmpty,
          preservedOutput = original.output,
          preservedPartitioning = original.outputPartitioning,
          preservedOrdering = original.outputOrdering)
    }

  private def tryFuseUnary(op: SparkPlan, child: SparkPlan)(implicit s: Settings): SparkPlan = child match {
    case BoltFusedExec(prevChild, Nil, PipelineStage(prevOps, inputSchema, _), _, _, _, _, _, _, _) =>
      fuse(op, PipelineStage(prevOps :+ op, inputSchema, op.output), prevChild)
    case _ =>
      fuse(op, PipelineStage(Seq(op), child.output, op.output), child)
  }

  private def tryFuseAggregate(agg: HashAggregateExec)(implicit s: Settings): SparkPlan = {
    val (baseChild, stage) = agg.child match {
      case BoltFusedExec(prevChild, Nil, PipelineStage(prevOps, inSchema, _), _, _, _, _, _, _, _) =>
        (prevChild, AggregateStage(prevOps, agg, inSchema))

      // Partial and Final with no exchange between them collapse into one Complete aggregate.
      case BoltFusedExec(prevChild, Nil, AggregateStage(prevOps, partialAgg, inSchema), _, _, _, _, _, _, _)
          if agg.aggregateExpressions.nonEmpty &&
            agg.aggregateExpressions.forall(_.mode == Final) &&
            partialAgg.aggregateExpressions.forall(_.mode == Partial) &&
            agg.groupingExpressions.length == partialAgg.groupingExpressions.length &&
            agg.aggregateExpressions.length == partialAgg.aggregateExpressions.length =>
        val completeAgg = agg.copy(
          aggregateExpressions = agg.aggregateExpressions.map(_.copy(mode = Complete)),
          initialInputBufferOffset = 0,
          child = partialAgg.child)
        (prevChild, AggregateStage(prevOps, completeAgg, inSchema))

      case prev @ BoltFusedExec(prevChild, Nil, AggregateStage(_, innerAgg, _), innerPayload, _, _, _, _, _, _)
          if prevChild.outputPartitioning == SinglePartition &&
            !innerAgg.aggregateExpressions.exists(_.mode == Partial) &&
            agg.aggregateExpressions.nonEmpty &&
            agg.aggregateExpressions.forall(ae => ae.mode == Partial || ae.mode == Complete) =>
        (prevChild, SubqueryAggregateStage(innerPayload, agg, prev.output, prevChild.output))

      case other =>
        (other, AggregateStage(Nil, agg, other.output))
    }

    val aggExprs = stage match {
      case a: AggregateStage => a.agg.aggregateExpressions
      case _ => agg.aggregateExpressions
    }
    // Partial aggregates may stream batch-by-batch because Final merges keys. Everything else,
    // including a subquery whose inner GROUP BY must see the whole partition, needs it at once.
    val isPartial = aggExprs.nonEmpty && aggExprs.forall(_.mode == Partial)
    val streams = isPartial && !stage.isInstanceOf[SubqueryAggregateStage]
    fuse(
      agg,
      stage,
      baseChild,
      requiresFullPartition = !streams,
      requiresSingleRowOnEmpty = agg.groupingExpressions.isEmpty)
  }

  private def tryFuseSort(sort: SortExec)(implicit s: Settings): SparkPlan = {
    val (baseChild, upstreamOps, inputSchema) = sort.child match {
      case BoltFusedExec(prevChild, Nil, PipelineStage(prevOps, inSchema, _), _, _, _, _, _, _, _) =>
        (prevChild, prevOps, inSchema)
      case other =>
        (other, Nil, other.output)
    }
    fuse(sort, SortStage(upstreamOps, sort, inputSchema), baseChild, requiresFullPartition = true)
  }

  private def tryFuseBroadcastJoin(bhj: BroadcastHashJoinExec)(implicit s: Settings): SparkPlan = {
    val (probeChild, rawBuildChild) = bhj.buildSide match {
      case BuildLeft => (bhj.right, bhj.left)
      case BuildRight => (bhj.left, bhj.right)
    }
    BoltColumnarRule.extractBroadcastExchange(rawBuildChild) match {
      case None => bhj
      case Some(_) =>
        // The build side stays Spark's own broadcast (also when AQE already materialized it or it
        // is reused); tasks read its rows back out of the HashedRelation.
        fuse(
          bhj,
          BroadcastJoinStage(bhj, probeChild.output, rawBuildChild.output),
          probeChild,
          buildChildren = Seq(rawBuildChild))
    }
  }

}

object BoltColumnarRule {

  /** Unwraps `ReusedExchangeExec` and AQE `BroadcastQueryStageExec` down to the `BroadcastExchangeExec`. */
  @scala.annotation.tailrec
  def extractBroadcastExchange(plan: SparkPlan): Option[BroadcastExchangeExec] = plan match {
    case b: BroadcastExchangeExec => Some(b)
    case r: ReusedExchangeExec => extractBroadcastExchange(r.child)
    case bqs: BroadcastQueryStageExec => extractBroadcastExchange(bqs.plan)
    case _ => None
  }
}
