// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.rules

import java.time.{Instant, LocalDate, ZoneOffset}
import java.time.format.DateTimeFormatter

import org.apache.spark.sql.catalyst.expressions._
import org.apache.spark.sql.catalyst.expressions.aggregate._
import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight}
import org.apache.spark.sql.catalyst.plans._
import org.apache.spark.sql.execution._
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec
import org.apache.spark.sql.types._
import org.apache.spark.unsafe.types.UTF8String

/**
 * Lowers fusible Spark physical subtrees into canonical SQL for Craton Bolt.
 *
 * This is the single source of truth for what Bolt can run: every shape,
 * expression, type and semantic rule that has no exact Bolt equivalent raises a
 * rejection while lowering, so "supported" always means "lowerable with Spark's
 * semantics". [[emit]] turns that into `Left(reason)` / `Right(sql)`.
 */
object BoltPlanEmitter {

  val DefaultInputTableName = "__input_0"
  val DefaultBuildTableName = "__build_0"
  val MaxInListSize = 64

  private val SubqueryAlias = "__sub_0"
  private val TimestampUtcFormatter =
    DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss.SSSSSS").withZone(ZoneOffset.UTC)

  /** A validated, fusible Spark physical subtree rooted at one of the supported stage shapes. */
  sealed trait FusedSubtree {
    def output: Seq[Attribute]
    def inputSchema: Seq[Attribute]
    /** Broadcast tables the stage reads, by SQL table name. */
    def broadcasts: Map[String, Seq[Attribute]] = Map.empty
  }

  /** Chain of FilterExec / ProjectExec ordered bottom-up (earliest first). */
  final case class PipelineStage(
      ops: Seq[SparkPlan],
      inputSchema: Seq[Attribute],
      output: Seq[Attribute])
      extends FusedSubtree

  /** Optional Filter/Project pipeline feeding a HashAggregateExec. */
  final case class AggregateStage(
      upstreamOps: Seq[SparkPlan],
      agg: HashAggregateExec,
      inputSchema: Seq[Attribute])
      extends FusedSubtree {
    override def output: Seq[Attribute] = agg.output
  }

  /**
   * HashAggregateExec layered over a completed upstream SQL subquery (e.g. COUNT(*) over GROUP BY).
   * `subquerySchema` is the inner query's output; `inputSchema` is the raw `__input_0` batch it reads.
   */
  final case class SubqueryAggregateStage(
      innerSql: String,
      agg: HashAggregateExec,
      subquerySchema: Seq[Attribute],
      inputSchema: Seq[Attribute])
      extends FusedSubtree {
    override def output: Seq[Attribute] = agg.output
  }

  /** Optional Filter/Project pipeline feeding a SortExec. */
  final case class SortStage(
      upstreamOps: Seq[SparkPlan],
      sort: SortExec,
      inputSchema: Seq[Attribute])
      extends FusedSubtree {
    override def output: Seq[Attribute] = sort.output
  }

  /** BroadcastHashJoinExec with streaming probe side and broadcast build side. */
  final case class BroadcastJoinStage(
      join: BroadcastHashJoinExec,
      probeSchema: Seq[Attribute],
      buildSchema: Seq[Attribute])
      extends FusedSubtree {
    override def inputSchema: Seq[Attribute] = probeSchema
    override def output: Seq[Attribute] = join.output
    override def broadcasts: Map[String, Seq[Attribute]] = Map(DefaultBuildTableName -> buildSchema)
  }

  /** Raised while lowering when Bolt cannot reproduce Spark's semantics. */
  private final class Unsupported(reason: String) extends RuntimeException(reason, null, false, false)

  private def unsupported(reason: String): Nothing = throw new Unsupported(reason)

  /** `Right(sql)` when Bolt can run `stage` with Spark's semantics, `Left(reason)` otherwise. */
  def emit(stage: FusedSubtree): Either[String, String] =
    try scala.util.Right(emitSql(stage))
    catch { case u: Unsupported => scala.util.Left(u.getMessage) }

  private def emitSql(stage: FusedSubtree): String = {
    (stage.inputSchema ++ stage.output ++ stage.broadcasts.values.flatten)
      .foreach(a => requireType(a.dataType, s"Column '${a.name}'"))
    stage match {
      case PipelineStage(ops, inputSchema, _) =>
        emitPipelineSql(ops, inputSchema)

      case AggregateStage(upstreamOps, agg, inputSchema) =>
        emitAggregateSql(upstreamOps, agg, inputSchema, quoteIdent(DefaultInputTableName))

      case SubqueryAggregateStage(innerSql, agg, subquerySchema, _) =>
        subquerySchema.foreach(a => requireType(a.dataType, s"Column '${a.name}'"))
        emitAggregateSql(Nil, agg, subquerySchema, s"($innerSql) AS ${quoteIdent(SubqueryAlias)}")

      case SortStage(upstreamOps, sort, inputSchema) =>
        emitSortSql(upstreamOps, sort, inputSchema)

      case BroadcastJoinStage(bhj, probeSchema, buildSchema) =>
        emitBroadcastJoinSql(bhj, probeSchema, buildSchema)
    }
  }

  // ---------------------------------------------------------------------------
  // Stage Emitters
  // ---------------------------------------------------------------------------

  /** Symbolic column bindings plus conjunctive WHERE predicates of a folded Filter/Project chain. */
  private case class PipelineState(
      bindings: Map[ExprId, Expression],
      predicates: Seq[Expression],
      currentOutput: Seq[NamedExpression])

  private def foldPipeline(ops: Seq[SparkPlan], inputSchema: Seq[Attribute]): PipelineState = {
    val initialBindings: Map[ExprId, Expression] = inputSchema.map(a => a.exprId -> (a: Expression)).toMap
    ops.foldLeft(PipelineState(initialBindings, Nil, inputSchema)) {
      case (state, f: FilterExec) =>
        if (f.condition.exists(_.dataType.isInstanceOf[DecimalType])) {
          unsupported("DecimalType predicates in FilterExec are not supported by Bolt")
        }
        state.copy(predicates = state.predicates :+ substituteExpr(f.condition, state.bindings))

      case (state, p: ProjectExec) =>
        val resolvedProj = p.projectList.map(ne => substituteNamedExpr(ne, state.bindings))
        val nextBindings = resolvedProj.map {
          case a @ Alias(child, _) => a.exprId -> child
          case a: Attribute => a.exprId -> state.bindings.getOrElse(a.exprId, a)
          case other => other.exprId -> other
        }.toMap
        state.copy(bindings = nextBindings, currentOutput = resolvedProj)

      case (_, other) =>
        unsupported(s"Unsupported physical operator: ${other.nodeName}")
    }
  }

  private def emitPipelineSql(ops: Seq[SparkPlan], inputSchema: Seq[Attribute]): String = {
    val state = foldPipeline(ops, inputSchema)
    val baseNames = BoltSchema.colNames(inputSchema)
    val outNames = BoltSchema.colNames(state.currentOutput.map(_.toAttribute))
    val selectClause =
      if (state.currentOutput.isEmpty) "1 AS \"__bolt_row\""
      else state.currentOutput.map(ne => emitSelectItem(ne, baseNames, outNames)).mkString(", ")
    s"SELECT $selectClause FROM ${quoteIdent(DefaultInputTableName)}${emitWhereClause(state.predicates, baseNames)}"
  }

  private def emitSortSql(upstreamOps: Seq[SparkPlan], sort: SortExec, inputSchema: Seq[Attribute]): String = {
    if (sort.sortOrder.isEmpty) unsupported("SortExec with empty sortOrder rejected")
    val state = foldPipeline(upstreamOps, inputSchema)
    val baseNames = BoltSchema.colNames(inputSchema)
    val outNames = BoltSchema.colNames(state.currentOutput.map(_.toAttribute))
    val selectClause = state.currentOutput.map(ne => emitSelectItem(ne, baseNames, outNames)).mkString(", ")

    val orderClause = sort.sortOrder.map { order =>
      val attr = order.child match {
        case a: Attribute if sort.output.exists(_.exprId == a.exprId) => a
        case a: Attribute => unsupported(s"Sort key ${a.sql} is not present in SortExec output")
        case other => unsupported(s"Bolt ORDER BY requires bare output column attribute, got: ${other.sql}")
      }
      requireType(attr.dataType, "Sort key")
      val colName = outNames.getOrElse(attr.exprId, BoltSchema.uniqueColName(attr))
      val dir = if (order.direction == Ascending) "ASC" else "DESC"
      val nulls = if (order.nullOrdering == NullsFirst) "NULLS FIRST" else "NULLS LAST"
      s"${quoteIdent(colName)} $dir $nulls"
    }.mkString(", ")

    s"SELECT $selectClause FROM ${quoteIdent(DefaultInputTableName)}" +
      s"${emitWhereClause(state.predicates, baseNames)} ORDER BY $orderClause"
  }

  private def emitAggregateSql(
      upstreamOps: Seq[SparkPlan],
      agg: HashAggregateExec,
      inputSchema: Seq[Attribute],
      fromSource: String): String = {
    checkAggregateShape(agg)
    val state = foldPipeline(upstreamOps, inputSchema)
    val baseNames = BoltSchema.colNames(inputSchema)
    val outNames = BoltSchema.colNames(agg.output)

    val resolvedGroupings = agg.groupingExpressions.map(g => substituteNamedExpr(g, state.bindings))
    val groupingSql = resolvedGroupings.map(g => emitExpr(stripAlias(g), baseNames))
    // Original grouping ExprIds map to their lowered SQL so resultExpressions can inline them.
    val groupingRefSqlById = agg.groupingExpressions.map(_.exprId).zip(groupingSql).toMap

    val isPartialStage = agg.aggregateExpressions.headOption.exists(_.mode == Partial)
    val selectItems =
      if (isPartialStage) {
        emitPartialAggregateSelectItems(agg, groupingSql, state.bindings, baseNames, outNames)
      } else {
        emitFinalOrCompleteSelectItems(agg, groupingRefSqlById, state.bindings, baseNames, outNames)
      }

    val groupByClause = if (groupingSql.isEmpty) "" else s" GROUP BY ${groupingSql.mkString(", ")}"
    s"SELECT ${selectItems.mkString(", ")} FROM $fromSource" +
      s"${emitWhereClause(state.predicates, baseNames)}$groupByClause"
  }

  private def checkAggregateShape(agg: HashAggregateExec): Unit = {
    if (agg.initialInputBufferOffset != 0) {
      unsupported(s"Non-zero initialInputBufferOffset (${agg.initialInputBufferOffset}) unsupported")
    }
    val modes = agg.aggregateExpressions.map(_.mode).distinct
    if (modes.size > 1) unsupported(s"Mixed aggregate modes in single HashAggregateExec: $modes")
    agg.aggregateExpressions.foreach { ae =>
      if (ae.filter.isDefined) unsupported("Aggregate FILTER (WHERE ...) clause is not supported by Bolt")
      if (ae.isDistinct) unsupported("DISTINCT inside aggregate is not supported by Bolt")
      if (ae.mode == PartialMerge) unsupported("PartialMerge aggregates must emit merge buffers; unsupported by Bolt")
    }
    if (modes.contains(Final)) {
      val expectedInputCols = agg.groupingExpressions.length +
        agg.aggregateExpressions.map(_.aggregateFunction.inputAggBufferAttributes.length).sum
      if (agg.child.output.length != expectedInputCols) {
        unsupported(s"Final HashAggregateExec input arity ${agg.child.output.length} != expected $expectedInputCols")
      }
    }
  }

  /** Exact Spark `aggBufferAttributes` columns for `Partial` mode, matching downstream `Final` column-for-column. */
  private def emitPartialAggregateSelectItems(
      agg: HashAggregateExec,
      groupingSql: Seq[String],
      bindings: Map[ExprId, Expression],
      baseNames: Map[ExprId, String],
      outNames: Map[ExprId, String]): Seq[String] = {
    def outAlias(attr: Attribute): String =
      quoteIdent(outNames.getOrElse(attr.exprId, BoltSchema.uniqueColName(attr)))

    val groupingItems = agg.groupingExpressions.zip(groupingSql).map { case (orig, sql) =>
      s"$sql AS ${outAlias(orig.toAttribute)}"
    }

    val bufferItems = agg.aggregateExpressions.flatMap { ae =>
      val bufAttrs = ae.aggregateFunction.aggBufferAttributes
      ae.aggregateFunction match {
        case c: Count =>
          Seq(s"${emitCountSql(countArg(c, bindings), baseNames)} AS ${outAlias(bufAttrs.head)}")

        case s: Sum =>
          val arg = sumArg(s, bindings)
          val sumSql = emitSumSql(arg, s.dataType, baseNames)
          s.dataType match {
            case _: DecimalType =>
              // Spark Decimal Sum partial buffer is (sum: Decimal, isEmpty: Boolean).
              val isEmptySql = s"CASE WHEN ${emitCountSql(arg, baseNames)} = 0 THEN TRUE ELSE FALSE END"
              Seq(s"$sumSql AS ${outAlias(bufAttrs(0))}", s"$isEmptySql AS ${outAlias(bufAttrs(1))}")
            case _ =>
              Seq(s"$sumSql AS ${outAlias(bufAttrs.head)}")
          }

        case m: Min =>
          Seq(s"MIN(${emitExpr(substituteExpr(m.child, bindings), baseNames)}) AS ${outAlias(bufAttrs.head)}")

        case m: Max =>
          Seq(s"MAX(${emitExpr(substituteExpr(m.child, bindings), baseNames)}) AS ${outAlias(bufAttrs.head)}")

        case a: Average =>
          // An empty partition still emits one scalar buffer row, where Bolt's SUM is NULL but
          // Spark's buffer sum is 0; Bolt cannot wrap the aggregate in COALESCE.
          if (agg.groupingExpressions.isEmpty) unsupported("Scalar partial AVG over an empty partition would emit a NULL sum buffer")
          // Spark Average partial buffer is (sum: Double, count: Long). Spark adds
          // coalesce(child, 0) to a sum that starts at 0, so an all-NULL group must emit 0.0.
          val arg = averageArg(a, bindings)
          Seq(
            s"SUM(COALESCE(CAST(${emitExpr(arg, baseNames)} AS DOUBLE), 0.0)) AS ${outAlias(bufAttrs(0))}",
            s"${emitCountSql(arg, baseNames)} AS ${outAlias(bufAttrs(1))}")

        case other =>
          unsupported(s"Unsupported aggregate function in ${ae.mode} mode: ${other.prettyName}")
      }
    }

    groupingItems ++ bufferItems
  }

  /** `Final` / `Complete` outputs: `resultExpressions` rewritten over grouping and aggregate SQL. */
  private def emitFinalOrCompleteSelectItems(
      agg: HashAggregateExec,
      groupingRefSqlById: Map[ExprId, String],
      bindings: Map[ExprId, Expression],
      baseNames: Map[ExprId, String],
      outNames: Map[ExprId, String]): Seq[String] = {
    val childBufNames = BoltSchema.colNames(agg.child.output)
    // Spark binds Final inputAggBufferAttributes positionally to agg.child.output after the grouping columns.
    val bufferStarts = agg.aggregateExpressions
      .map(_.aggregateFunction.inputAggBufferAttributes.length)
      .scanLeft(agg.groupingExpressions.length)(_ + _)
    val aggSqlById = agg.aggregateExpressions.zip(agg.aggregateAttributes).zip(bufferStarts).map {
      case ((ae, attr), start) =>
        val sql = ae.mode match {
          case Complete =>
            emitCompleteAggSql(ae.aggregateFunction, bindings, baseNames)
          case _ =>
            val numBuf = ae.aggregateFunction.inputAggBufferAttributes.length
            emitFinalAggSql(ae.aggregateFunction, agg.child.output.slice(start, start + numBuf), childBufNames)
        }
        attr.exprId -> sql
    }.toMap

    agg.resultExpressions.map { re =>
      val exprSql = emitResultExprWithAggMap(re, groupingRefSqlById, aggSqlById, baseNames)
      val outCol = outNames.getOrElse(re.exprId, BoltSchema.uniqueColName(re.toAttribute))
      s"$exprSql AS ${quoteIdent(outCol)}"
    }
  }

  private def emitCompleteAggSql(
      fn: AggregateFunction,
      bindings: Map[ExprId, Expression],
      baseNames: Map[ExprId, String]): String = fn match {
    case c: Count =>
      emitCountSql(countArg(c, bindings), baseNames)
    case s: Sum =>
      emitSumSql(sumArg(s, bindings), s.dataType, baseNames)
    case m: Min =>
      s"MIN(${emitExpr(substituteExpr(m.child, bindings), baseNames)})"
    case m: Max =>
      s"MAX(${emitExpr(substituteExpr(m.child, bindings), baseNames)})"
    case a: Average =>
      s"AVG(CAST(${emitExpr(averageArg(a, bindings), baseNames)} AS DOUBLE))"
    case s: StddevPop =>
      s"STDDEV_POP(${emitExpr(momentArg(s, bindings), baseNames)})"
    case s: StddevSamp =>
      s"STDDEV_SAMP(${emitExpr(momentArg(s, bindings), baseNames)})"
    case v: VariancePop =>
      s"VAR_POP(${emitExpr(momentArg(v, bindings), baseNames)})"
    case v: VarianceSamp =>
      s"VAR_SAMP(${emitExpr(momentArg(v, bindings), baseNames)})"
    case other =>
      unsupported(s"Unsupported aggregate function: ${other.prettyName}")
  }

  private def emitFinalAggSql(
      fn: AggregateFunction,
      inputBufs: Seq[Attribute],
      inNames: Map[ExprId, String]): String = {
    def inCol(idx: Int): String = {
      val attr = inputBufs(idx)
      quoteIdent(inNames.getOrElse(attr.exprId, BoltSchema.uniqueColName(attr)))
    }

    fn match {
      case _: Count =>
        s"COALESCE(SUM(${inCol(0)}), 0)"
      case s: Sum =>
        checkSum(s)
        s.dataType match {
          case _: DecimalType =>
            // If every partial partition was empty (all isEmpty = true), SQL SUM is NULL.
            s"CASE WHEN MIN(CASE WHEN ${inCol(1)} THEN 1 ELSE 0 END) = 1 THEN NULL ELSE SUM(${inCol(0)}) END"
          case _ =>
            s"SUM(${inCol(0)})"
        }
      case _: Min =>
        s"MIN(${inCol(0)})"
      case _: Max =>
        s"MAX(${inCol(0)})"
      case a: Average =>
        checkAverage(a)
        val totalCnt = s"SUM(${inCol(1)})"
        s"CASE WHEN COALESCE($totalCnt, 0) = 0 THEN NULL ELSE CAST(SUM(${inCol(0)}) AS DOUBLE) / CAST($totalCnt AS DOUBLE) END"
      case other =>
        unsupported(s"Unsupported aggregate function in Final mode: ${other.prettyName}")
    }
  }

  /** COUNT supports exactly one argument. */
  private def countArg(c: Count, bindings: Map[ExprId, Expression]): Expression = {
    if (c.children.size != 1) unsupported(s"Multi-argument COUNT(${c.children.size} args) is not supported")
    substituteExpr(c.children.head, bindings)
  }

  private def checkSum(s: Sum): Unit = {
    if (s.child.dataType == DateType || s.child.dataType == TimestampType) {
      unsupported("SUM over DateType/TimestampType is unsupported by Bolt")
    }
    s.dataType match {
      // A Decimal(38, _) sum can overflow: Spark (non-ANSI) returns NULL, Bolt raises an error.
      case d: DecimalType if d.precision >= BoltSchema.MaxDecimalPrecision && s.evalMode != EvalMode.ANSI =>
        unsupported(s"SUM into ${d.simpleString} may overflow to NULL in Spark but errors in Bolt")
      case _ =>
    }
  }

  private def sumArg(s: Sum, bindings: Map[ExprId, Expression]): Expression = {
    checkSum(s)
    substituteExpr(s.child, bindings)
  }

  /** AVG runs in DOUBLE on Bolt, so only primitive numeric input keeps Spark's result exactly. */
  private def checkAverage(a: Average): Unit =
    if (!isPrimitiveNumeric(a.child.dataType)) {
      unsupported(s"AVG over ${a.child.dataType.simpleString} would lose precision on Bolt's DOUBLE path")
    }

  private def averageArg(a: Average, bindings: Map[ExprId, Expression]): Expression = {
    checkAverage(a)
    substituteExpr(a.child, bindings)
  }

  /** Spark's variance/stddev buffers are (n, avg, m2), so only Complete mode lowers to SQL. */
  private def momentArg(fn: AggregateFunction, bindings: Map[ExprId, Expression]): Expression = {
    val child = fn.children.head
    if (!isPrimitiveNumeric(child.dataType)) {
      unsupported(s"${fn.prettyName} requires primitive numeric operand, got ${child.dataType.simpleString}")
    }
    substituteExpr(child, bindings)
  }

  private def emitCountSql(arg: Expression, baseNames: Map[ExprId, String]): String = arg match {
    case Literal(v, _) if v != null => "COUNT(*)"
    case _ => s"COUNT(${emitExpr(arg, baseNames)})"
  }

  private def emitSumSql(arg: Expression, sparkResultType: DataType, baseNames: Map[ExprId, String]): String = {
    val exprSql = emitExpr(arg, baseNames)
    (arg.dataType, sparkResultType) match {
      // Bolt keeps SUM(Float32) as Float32 whereas Spark widens SUM(Float) to Double.
      case (FloatType, DoubleType) =>
        s"SUM(CAST($exprSql AS DOUBLE))"
      case (dIn: DecimalType, dOut: DecimalType) if dIn != dOut =>
        s"SUM(CAST($exprSql AS DECIMAL(${dOut.precision}, ${dOut.scale})))"
      case _ =>
        s"SUM($exprSql)"
    }
  }

  private def emitBroadcastJoinSql(
      bhj: BroadcastHashJoinExec,
      probeSchema: Seq[Attribute],
      buildSchema: Seq[Attribute]): String = {
    if (bhj.isNullAwareAntiJoin) unsupported("Null-aware anti join is not supported by Bolt")
    if (bhj.condition.isDefined) unsupported("Non-equi BroadcastHashJoin condition is not supported by Bolt")
    if (bhj.leftKeys.isEmpty || bhj.leftKeys.length != bhj.rightKeys.length) {
      unsupported("BroadcastHashJoin requires matching non-empty equi-join keys")
    }

    val leftIsProbe = bhj.buildSide == BuildRight
    // `probe JOIN build`: with BuildLeft the probe is Spark's right side, so LEFT and RIGHT swap.
    val joinKeyword = (bhj.joinType, leftIsProbe) match {
      case (Inner, _) => "INNER JOIN"
      case (FullOuter, _) => "FULL OUTER JOIN"
      case (LeftOuter, true) | (RightOuter, false) => "LEFT OUTER JOIN"
      case (RightOuter, true) | (LeftOuter, false) => "RIGHT OUTER JOIN"
      case (other, _) => unsupported(s"Unsupported BroadcastHashJoin type: $other")
    }

    val probeTable = quoteIdent(DefaultInputTableName)
    val buildTable = quoteIdent(DefaultBuildTableName)
    val probeNames = BoltSchema.colNames(probeSchema)
    val buildNames = BoltSchema.colNames(buildSchema)
    val outNames = BoltSchema.colNames(bhj.output)
    val (leftTable, leftNames, rightTable, rightNames) =
      if (leftIsProbe) (probeTable, probeNames, buildTable, buildNames)
      else (buildTable, buildNames, probeTable, probeNames)

    def column(table: String, names: Map[ExprId, String], key: Expression): String = key match {
      case a: Attribute => s"$table.${quoteIdent(names(a.exprId))}"
      case other => unsupported(s"Bolt JOIN keys must be bare column attributes, got ${other.sql}")
    }
    def selectItem(table: String, names: Map[ExprId, String], attr: Attribute): String =
      s"$table.${quoteIdent(names(attr.exprId))} AS " +
        quoteIdent(outNames.getOrElse(attr.exprId, BoltSchema.uniqueColName(attr)))

    val onConds = bhj.leftKeys.zip(bhj.rightKeys).map { case (lk, rk) =>
      if (lk.dataType != rk.dataType) {
        unsupported(s"Cross-type join key unsupported (${lk.dataType.simpleString} = ${rk.dataType.simpleString})")
      }
      requireType(lk.dataType, "Join key")
      s"${column(leftTable, leftNames, lk)} = ${column(rightTable, rightNames, rk)}"
    }.mkString(" AND ")

    val items = bhj.left.output.map(selectItem(leftTable, leftNames, _)) ++
      bhj.right.output.map(selectItem(rightTable, rightNames, _))
    s"SELECT ${items.mkString(", ")} FROM $probeTable $joinKeyword $buildTable ON $onConds"
  }

  // ---------------------------------------------------------------------------
  // Expression Lowering & Substitution Helpers
  // ---------------------------------------------------------------------------

  private def emitResultExprWithAggMap(
      expr: Expression,
      groupingSql: Map[ExprId, String],
      aggSql: Map[ExprId, String],
      baseNames: Map[ExprId, String]): String = expr match {
    case Alias(child, _) =>
      emitResultExprWithAggMap(child, groupingSql, aggSql, baseNames)
    case a: Attribute =>
      aggSql.get(a.exprId)
        .orElse(groupingSql.get(a.exprId))
        .getOrElse(emitExpr(a, baseNames))
    case other =>
      val replaced = other.transformDown {
        case a: Attribute =>
          aggSql.get(a.exprId).orElse(groupingSql.get(a.exprId)) match {
            case Some(sqlSnippet) => PreRenderedSql(sqlSnippet, a.dataType, a.nullable)
            case None => a
          }
      }
      emitExpr(replaced, baseNames)
  }

  /** Placeholder carrying pre-lowered SQL text during post-aggregate projection. */
  private case class PreRenderedSql(sqlSnippet: String, dataType: DataType, nullable: Boolean)
      extends LeafExpression with Unevaluable

  private def stripAlias(e: Expression): Expression = e match {
    case Alias(child, _) => child
    case other => other
  }

  private def substituteNamedExpr(ne: NamedExpression, bindings: Map[ExprId, Expression]): NamedExpression =
    ne match {
      case a: Attribute =>
        bindings.get(a.exprId) match {
          case Some(bound: Attribute) if bound.exprId == a.exprId => bound
          case Some(bound) => Alias(bound, a.name)(exprId = a.exprId)
          case None => a
        }
      case al @ Alias(child, name) =>
        Alias(substituteExpr(child, bindings), name)(
          exprId = al.exprId,
          qualifier = al.qualifier,
          explicitMetadata = al.explicitMetadata)
      case other =>
        substituteExpr(other, bindings).asInstanceOf[NamedExpression]
    }

  private def substituteExpr(expr: Expression, bindings: Map[ExprId, Expression]): Expression =
    expr.transformDown { case a: Attribute => bindings.getOrElse(a.exprId, a) }

  private def emitSelectItem(
      ne: NamedExpression,
      baseNames: Map[ExprId, String],
      outNames: Map[ExprId, String]): String = {
    val outAlias = quoteIdent(outNames.getOrElse(ne.exprId, BoltSchema.uniqueColName(ne.toAttribute)))
    s"${emitExpr(stripAlias(ne), baseNames)} AS $outAlias"
  }

  private def emitWhereClause(predicates: Seq[Expression], baseNames: Map[ExprId, String]): String =
    if (predicates.isEmpty) ""
    else " WHERE " + predicates.map(p => s"(${emitExpr(p, baseNames)})").mkString(" AND ")

  private def emitExpr(expr: Expression, baseNames: Map[ExprId, String]): String = {
    def e(x: Expression): String = emitExpr(x, baseNames)
    expr match {
      case p: PreRenderedSql =>
        p.sqlSnippet

      case a: Attribute =>
        requireType(a.dataType, s"Attribute '${a.name}'")
        quoteIdent(baseNames.getOrElse(a.exprId, a.name))

      case l: Literal =>
        checkLiteral(l)
        formatLiteral(l.value, l.dataType)

      case Alias(child, _) =>
        e(child)

      case c: CheckOverflow =>
        // Spark non-ANSI CheckOverflow(nullOnOverflow=true) returns NULL on overflow,
        // whereas Bolt Decimal128 raises an error when precision 38 or narrowing casts overflow.
        if (c.nullOnOverflow && (c.dataType.precision >= BoltSchema.MaxDecimalPrecision || c.child.isInstanceOf[Cast])) {
          unsupported(s"CheckOverflow(nullOnOverflow=true, target=${c.dataType.simpleString}) may diverge from Bolt overflow error")
        }
        requireType(c.dataType, "CheckOverflow target")
        s"CAST(${e(c.child)} AS DECIMAL(${c.dataType.precision}, ${c.dataType.scale}))"

      case UnaryMinus(child, _) =>
        if (!isNumericOrDecimal(child.dataType)) {
          unsupported(s"UnaryMinus requires numeric/decimal operand, got ${child.dataType}")
        }
        s"(-(${e(child)}))"

      case Add(l, r, mode) => s"(${arithmetic("+", l, r, mode, baseNames)})"
      case Subtract(l, r, mode) => s"(${arithmetic("-", l, r, mode, baseNames)})"
      case Multiply(l, r, mode) => s"(${arithmetic("*", l, r, mode, baseNames)})"
      case Divide(l, r, evalMode) =>
        // Bolt rejects Decimal128 division unless BOLT_LEGACY_ARITHMETIC=1 because
        // the legacy GPU quotient path returns 0 instead of SQL NULL/error on / 0.
        if (l.dataType.isInstanceOf[DecimalType] || r.dataType.isInstanceOf[DecimalType]) {
          unsupported("Decimal128 division is disabled by default in Bolt")
        }
        if (evalMode == EvalMode.ANSI) unsupported("ANSI Divide (error on / 0) is not supported on Bolt float path")
        if (!isPrimitiveNumeric(l.dataType) || !isPrimitiveNumeric(r.dataType)) {
          unsupported(s"Arithmetic '/' unsupported for (${l.dataType.simpleString}, ${r.dataType.simpleString})")
        }
        // Spark Divide yields DoubleType (NULL on / 0 in LEGACY mode), whereas
        // Bolt's Int/Int is integer division and Float / 0 is +inf/NaN.
        s"(CAST(${e(l)} AS DOUBLE) / NULLIF(CAST(${e(r)} AS DOUBLE), 0.0))"

      case EqualTo(l, r) => s"(${comparison("=", l, r, baseNames)})"
      case LessThan(l, r) => s"(${comparison("<", l, r, baseNames)})"
      case LessThanOrEqual(l, r) => s"(${comparison("<=", l, r, baseNames)})"
      case GreaterThan(l, r) => s"(${comparison(">", l, r, baseNames)})"
      case GreaterThanOrEqual(l, r) => s"(${comparison(">=", l, r, baseNames)})"

      case IsNull(c) => s"(${e(c)} IS NULL)"
      case IsNotNull(c) => s"(${e(c)} IS NOT NULL)"

      case And(l, r) => s"(${e(l)} AND ${e(r)})"
      case Or(l, r) => s"(${e(l)} OR ${e(r)})"
      case Not(c) => s"(NOT (${e(c)}))"

      case In(value, list) =>
        if (list.isEmpty) unsupported("Empty IN list is unsupported")
        if (list.size > MaxInListSize) unsupported(s"IN list size ${list.size} exceeds Bolt limit of $MaxInListSize")
        if (!list.forall(_.isInstanceOf[Literal])) unsupported("IN list must contain literal values only")
        inList(e(value), value.dataType, list.map(e))

      case InSet(value, hset) =>
        if (hset.isEmpty) unsupported("Empty InSet is unsupported")
        if (hset.size > MaxInListSize) unsupported(s"InSet size ${hset.size} exceeds Bolt limit of $MaxInListSize")
        inList(e(value), value.dataType, hset.toSeq.map(v => e(Literal(v, value.dataType))))

      case c: Cast =>
        checkCast(c)
        val fn =
          if (c.evalMode == EvalMode.TRY ||
            (c.child.dataType == StringType && c.evalMode == EvalMode.LEGACY && c.dataType != StringType)) "TRY_CAST"
          else "CAST"
        s"$fn(${e(c.child)} AS ${formatSqlType(c.dataType)})"

      case CaseWhen(branches, elseValue) =>
        if (branches.isEmpty) unsupported("Empty CaseWhen rejected")
        requireType(expr.dataType, "CaseWhen result type")
        val whens = branches.map { case (cond, res) => s"WHEN ${e(cond)} THEN ${e(res)}" }.mkString(" ")
        s"(CASE $whens${elseValue.map(v => s" ELSE ${e(v)}").getOrElse("")} END)"

      case Coalesce(children) =>
        if (children.isEmpty) unsupported("Empty Coalesce rejected")
        requireType(expr.dataType, "Coalesce result type")
        s"COALESCE(${children.map(e).mkString(", ")})"

      case Like(left, Literal(pat: UTF8String, StringType), escapeChar) if pat != null =>
        val esc = if (escapeChar == '\u0000') "" else s" ESCAPE '${escapeSqlString(escapeChar.toString)}'"
        s"(${stringOperand(left, baseNames)} LIKE ${formatLiteral(pat, StringType)}$esc)"
      case _: Like =>
        unsupported("LIKE pattern must be a non-null string literal")

      case StartsWith(left, Literal(pat: UTF8String, StringType)) if pat != null =>
        likeLiteral(left, s"${escapeLikeLiteral(pat.toString)}%", baseNames)
      case EndsWith(left, Literal(pat: UTF8String, StringType)) if pat != null =>
        likeLiteral(left, s"%${escapeLikeLiteral(pat.toString)}", baseNames)
      case Contains(left, Literal(pat: UTF8String, StringType)) if pat != null =>
        likeLiteral(left, s"%${escapeLikeLiteral(pat.toString)}%", baseNames)

      case Upper(c) => s"UPPER(${stringOperand(c, baseNames)})"
      case Lower(c) => s"LOWER(${stringOperand(c, baseNames)})"
      case Length(c) => s"LENGTH(${stringOperand(c, baseNames)})"

      case Substring(str, Literal(pos: Int, IntegerType), Literal(len: Int, IntegerType)) if pos >= 1 && len >= 0 =>
        s"SUBSTRING(${stringOperand(str, baseNames)} FROM $pos FOR $len)"
      case _: Substring =>
        unsupported("SUBSTRING requires positive integer literal start and non-negative length")

      case other =>
        unsupported(s"Unsupported Catalyst expression '${other.prettyName}': ${other.sql}")
    }
  }

  private def arithmetic(
      op: String,
      left: Expression,
      right: Expression,
      mode: EvalMode.Value,
      baseNames: Map[ExprId, String]): String = {
    val (lt, rt) = (left.dataType, right.dataType)
    val typesOk =
      if (lt.isInstanceOf[DecimalType] || rt.isInstanceOf[DecimalType]) {
        isDecimalOrIntegral(lt) && isDecimalOrIntegral(rt)
      } else {
        isPrimitiveNumeric(lt) && isPrimitiveNumeric(rt)
      }
    if (!typesOk) unsupported(s"Arithmetic '$op' unsupported for (${lt.simpleString}, ${rt.simpleString})")
    // ANSI integer overflow must raise; Bolt's default IEEE mode wraps.
    if (mode == EvalMode.ANSI && (lt == IntegerType || lt == LongType)) {
      unsupported(s"ANSI integer '$op' must error on overflow; Bolt wraps")
    }
    s"${emitExpr(left, baseNames)} $op ${emitExpr(right, baseNames)}"
  }

  private def comparison(op: String, left: Expression, right: Expression, baseNames: Map[ExprId, String]): String = {
    val (lt, rt) = (left.dataType, right.dataType)
    requireType(lt, "Comparison operand")
    requireType(rt, "Comparison operand")
    val compatible =
      lt == rt ||
        (isPrimitiveNumeric(lt) && isPrimitiveNumeric(rt)) ||
        (isDecimalOrIntegral(lt) && isDecimalOrIntegral(rt) &&
          (lt.isInstanceOf[DecimalType] || rt.isInstanceOf[DecimalType]))
    if (!compatible) {
      unsupported(s"Incompatible comparison operand types (${lt.simpleString}, ${rt.simpleString})")
    }
    val (l, r) = (emitExpr(left, baseNames), emitExpr(right, baseNames))
    val (lNaN, rNaN) = (mayBeNaN(left), mayBeNaN(right))
    if (!lNaN && !rNaN) s"$l $op $r" else nanAwareComparison(op, l, lNaN, r, rNaN)
  }

  /** Float/double operands other than non-NULL literals (already checked finite) can hold NaN. */
  private def mayBeNaN(e: Expression): Boolean = (e.dataType == FloatType || e.dataType == DoubleType) &&
    !(e.isInstanceOf[Literal] && e.asInstanceOf[Literal].value != null)

  /**
   * Spark orders NaN above every other value and treats NaN = NaN as true, while
   * Bolt's default IEEE mode makes every NaN comparison false (`<>` included).
   * `x = x` is FALSE only for NaN (UNKNOWN for NULL), so plain boolean logic over it
   * keeps SQL three-valued logic (Bolt's own `SqlSemantics::Standard` rewrite).
   */
  private def nanAwareComparison(op: String, l: String, lNaN: Boolean, r: String, rNaN: Boolean): String = {
    // Spark `a < b`: a non-NaN `a` is below a NaN `b`; a NaN `a` is below nothing (IEEE `<` is FALSE).
    def less(a: String, aNaN: Boolean, b: String, bNaN: Boolean): String =
      (aNaN, bNaN) match {
        case (_, false) => s"($a < $b)"
        case (false, true) => s"(($a < $b) OR NOT ($b = $b))"
        case (true, true) => s"(($a < $b) OR (($a = $a) AND NOT ($b = $b)))"
      }
    op match {
      case "=" if lNaN && rNaN => s"(($l = $r) OR (NOT ($l = $l) AND NOT ($r = $r)))"
      case "=" => s"$l = $r"
      case "<" => less(l, lNaN, r, rNaN)
      case ">" => less(r, rNaN, l, lNaN)
      case "<=" => s"NOT ${less(r, rNaN, l, lNaN)}"
      case ">=" => s"NOT ${less(l, lNaN, r, rNaN)}"
    }
  }

  private def inList(lhs: String, valueType: DataType, items: Seq[String]): String =
    if (valueType == StringType) {
      // Bolt's IN rewriter is not wired for Utf8; emit an OR chain of equalities.
      s"(${items.map(item => s"($lhs = $item)").mkString(" OR ")})"
    } else {
      s"($lhs IN (${items.mkString(", ")}))"
    }

  private def checkCast(c: Cast): Unit = {
    val (src, dst) = (c.child.dataType, c.dataType)
    requireType(src, "CAST source")
    requireType(dst, "CAST target")
    val supported = (src, dst) match {
      case _ if src == dst => true
      // ANSI narrowing casts must error on overflow; Bolt wraps or saturates.
      case (s, d) if c.evalMode == EvalMode.ANSI && isNumericOrBool(s) && isNumericOrBool(d) && !isWidening(s, d) =>
        false
      // Bolt documents float -> integer CAST of NaN/inf/out-of-range values as unspecified.
      case (FloatType | DoubleType, IntegerType | LongType) => false
      case (s, d) if isNumericOrBool(s) && isNumericOrBool(d) => true
      case (_: DecimalType, _: DecimalType) => true
      case (IntegerType | LongType, _: DecimalType) => true
      case (_: DecimalType, IntegerType | LongType) => true
      // Bolt rejects TRY_CAST between Float and Decimal128 at type-check.
      case (FloatType | DoubleType, _: DecimalType) | (_: DecimalType, FloatType | DoubleType) =>
        c.evalMode != EvalMode.TRY
      // Spark LEGACY Cast(String -> Numeric) returns NULL on invalid text, matching TRY_CAST.
      case (StringType, IntegerType | LongType | FloatType | DoubleType | BooleanType) =>
        c.evalMode != EvalMode.ANSI
      case _ => false
    }
    if (!supported) {
      unsupported(s"Unsupported CAST(${src.simpleString} AS ${dst.simpleString}, mode=${c.evalMode})")
    }
  }

  /** Casts that can never overflow: bool/int -> long, and anything numeric into float/double. */
  private def isWidening(src: DataType, dst: DataType): Boolean = (src, dst) match {
    case (BooleanType | IntegerType, LongType) => true
    case (BooleanType, IntegerType) => true
    case (_, FloatType | DoubleType) => true
    case _ => false
  }

  private def stringOperand(child: Expression, baseNames: Map[ExprId, String]): String = {
    if (child.dataType != StringType) {
      unsupported(s"Expected StringType operand, got ${child.dataType.simpleString}")
    }
    emitExpr(child, baseNames)
  }

  private def likeLiteral(left: Expression, pattern: String, baseNames: Map[ExprId, String]): String =
    // Bolt's SQL dialect does not process backslash escapes, so '\' is the one-character escape.
    s"(${stringOperand(left, baseNames)} LIKE '$pattern' ESCAPE '\\')"

  private def checkLiteral(l: Literal): Unit = {
    requireType(l.dataType, "Literal type")
    l.value match {
      case f: Float if f.isNaN || f.isInfinite =>
        unsupported(s"Non-finite Float literal ($f) cannot be safely lowered to SQL")
      case d: Double if d.isNaN || d.isInfinite =>
        unsupported(s"Non-finite Double literal ($d) cannot be safely lowered to SQL")
      case s: UTF8String if s.toString.indexOf('\u0000') >= 0 =>
        unsupported("String literal containing NUL byte cannot be lowered to SQL")
      case _ =>
    }
  }

  private def requireType(dt: DataType, what: String): Unit =
    BoltSchema.unsupportedTypeReason(dt).foreach(reason => unsupported(s"$what: $reason"))

  private def formatSqlType(dt: DataType): String = dt match {
    case BooleanType => "BOOLEAN"
    case IntegerType => "INT"
    case LongType => "BIGINT"
    case FloatType => "REAL"
    case DoubleType => "DOUBLE"
    case StringType => "VARCHAR"
    case DateType => "DATE"
    case TimestampType => "TIMESTAMPTZ"
    case d: DecimalType => s"DECIMAL(${d.precision}, ${d.scale})"
    case other => unsupported(s"Unsupported SQL target type: ${other.simpleString}")
  }

  private def formatLiteral(value: Any, dt: DataType): String = {
    if (value == null) return "NULL"
    dt match {
      case BooleanType => if (value.asInstanceOf[Boolean]) "TRUE" else "FALSE"
      case IntegerType => s"CAST(${value.asInstanceOf[Int]} AS INT)"
      case LongType => value.asInstanceOf[Long].toString
      case FloatType => s"CAST(${value.asInstanceOf[Float]} AS REAL)"
      case DoubleType => value.asInstanceOf[Double].toString
      case StringType => s"'${escapeSqlString(value.toString)}'"
      case DateType => s"DATE '${LocalDate.ofEpochDay(value.asInstanceOf[Int].toLong)}'"
      case TimestampType =>
        val us = value.asInstanceOf[Long]
        val instant = Instant.ofEpochSecond(Math.floorDiv(us, 1000000L), Math.floorMod(us, 1000000L) * 1000L)
        s"TIMESTAMPTZ '${TimestampUtcFormatter.format(instant)}Z'"
      case d: DecimalType =>
        s"CAST('${value.asInstanceOf[Decimal].toPlainString}' AS DECIMAL(${d.precision}, ${d.scale}))"
      case other => unsupported(s"Unsupported literal type: ${other.simpleString}")
    }
  }

  def quoteIdent(ident: String): String = "\"" + ident.replace("\"", "\"\"") + "\""

  private def escapeSqlString(s: String): String = s.replace("'", "''")

  private def escapeLikeLiteral(s: String): String = s.flatMap {
    case '\\' => "\\\\"
    case '%' => "\\%"
    case '_' => "\\_"
    case '\'' => "''"
    case c => c.toString
  }

  private def isPrimitiveNumeric(dt: DataType): Boolean = dt match {
    case IntegerType | LongType | FloatType | DoubleType => true
    case _ => false
  }

  private def isNumericOrDecimal(dt: DataType): Boolean = isPrimitiveNumeric(dt) || dt.isInstanceOf[DecimalType]

  private def isDecimalOrIntegral(dt: DataType): Boolean =
    dt.isInstanceOf[DecimalType] || dt == IntegerType || dt == LongType

  private def isNumericOrBool(dt: DataType): Boolean = isPrimitiveNumeric(dt) || dt == BooleanType
}
