// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.functions.{broadcast, coalesce, col, lit, lower, substring, upper, when, length => sqlLength}
import org.apache.spark.sql.types._

import ar.com.craton.spark.exec.{BoltFusedExec, BoltGpuScanExec}
import ar.com.craton.spark.rules.BoltSchema

/**
 * Covers expression, join, type, and error-boundary branches not exercised by
 * the core differential suite.
 */
class BoltEdgeCasesSuite extends SparkTestBase {

  test("In/InSet (numeric & string), CaseWhen, Coalesce, Upper/Lower/Length/Substring, UnaryMinus, Divide", RequiresGpu) {
    val s = spark
    import s.implicits._

    val df = Seq(
      (1, 10.0, "AlphaBeta"),
      (2, 0.0, "gamma"),
      (3, -5.0, null.asInstanceOf[String]),
      (4, 2.5, "Delta")
    ).toDF("id", "v", "txt")

    val cpu = withBoltEnabled(false) {
      val q = df
        .filter(col("id").isin(1, 2, 4) && col("txt").isin("AlphaBeta", "gamma", "Delta"))
        .select(
          col("id"),
          (-col("v")).as("neg_v"),
          (col("v") / col("id")).as("div_v"),
          when(col("id") === 1, lit(100)).otherwise(lit(0)).as("cw"),
          coalesce(col("txt"), lit("missing")).as("coal"),
          upper(coalesce(col("txt"), lit(""))).as("u"),
          lower(coalesce(col("txt"), lit(""))).as("l"),
          sqlLength(coalesce(col("txt"), lit(""))).as("len"),
          substring(coalesce(col("txt"), lit("abcdef")), 1, 3).as("sub")
        )
      q.queryExecution.executedPlan
      q
    }

    withBoltEnabled(true) {
      val bolt = df
        .filter(col("id").isin(1, 2, 4) && col("txt").isin("AlphaBeta", "gamma", "Delta"))
        .select(
          col("id"),
          (-col("v")).as("neg_v"),
          (col("v") / col("id")).as("div_v"),
          when(col("id") === 1, lit(100)).otherwise(lit(0)).as("cw"),
          coalesce(col("txt"), lit("missing")).as("coal"),
          upper(coalesce(col("txt"), lit(""))).as("u"),
          lower(coalesce(col("txt"), lit(""))).as("l"),
          sqlLength(coalesce(col("txt"), lit(""))).as("len"),
          substring(coalesce(col("txt"), lit("abcdef")), 1, 3).as("sub")
        )
      checkAnswer(bolt, cpu)
    }
  }

  test("Divide by zero returns NULL in LEGACY mode and rejects ANSI mode", RequiresGpu) {
    val s = spark
    import s.implicits._

    val df = Seq((1, 0.0), (2, 2.0)).toDF("id", "d")
    val cpu = withBoltEnabled(false) {
      val q = df.select(col("id"), (lit(10.0) / col("d")).as("q"))
      q.queryExecution.executedPlan
      q
    }
    withBoltEnabled(true) {
      val bolt = df.select(col("id"), (lit(10.0) / col("d")).as("q"))
      checkAnswer(bolt, cpu)
    }

    withSqlConf("spark.sql.ansi.enabled" -> "true") {
      withBoltEnabled(true) {
        val q = df.select(col("id"), (lit(10.0) / col("d")).as("q"))
        q.queryExecution.executedPlan.collect { case f: BoltFusedExec => f } shouldBe empty
      }
    }
  }

  test("DateType and TimestampType literals and filters match CPU", RequiresGpu) {
    val s = spark
    import s.implicits._

    val df = Seq(
      (1, java.sql.Date.valueOf("2026-01-15"), java.sql.Timestamp.valueOf("2026-01-15 10:20:30")),
      (2, java.sql.Date.valueOf("2026-06-01"), java.sql.Timestamp.valueOf("2026-06-01 00:00:00"))
    ).toDF("id", "d", "ts")

    val cpu = withBoltEnabled(false) {
      val q = df.filter(col("d") > lit(java.sql.Date.valueOf("2026-02-01"))).select(col("id"), col("d"), col("ts"))
      q.queryExecution.executedPlan
      q
    }
    withBoltEnabled(true) {
      val bolt = df.filter(col("d") > lit(java.sql.Date.valueOf("2026-02-01"))).select(col("id"), col("d"), col("ts"))
      checkAnswer(bolt, cpu)
    }
  }

  test("RightOuter and FullOuter BroadcastHashJoin match CPU", RequiresGpu) {
    val s = spark
    import s.implicits._

    val left = Seq((1, "a"), (2, "b"), (3, "c")).toDF("id", "lval")
    val right = Seq((2, 20L), (4, 40L)).toDF("id", "rval")

    for (joinType <- Seq("right_outer", "full_outer")) {
      val cpu = withBoltEnabled(false) {
        val q = left.join(broadcast(right), Seq("id"), joinType)
        q.queryExecution.executedPlan
        q
      }
      withBoltEnabled(true) {
        val bolt = left.join(broadcast(right), Seq("id"), joinType)
        checkAnswer(bolt, cpu)
      }
    }
  }

  test("BoltPlanEmitter rejects >64 IN list and unsupported expressions cleanly") {
    val idAttr = AttributeReference("id", IntegerType, nullable = false)()
    val bigIn = (1 to 70).mkString(",")
    val s = spark
    import s.implicits._
    val df = Seq(1, 2, 70).toDF("id")
    withBoltEnabled(true) {
      val q = df.filter(s"id IN ($bigIn)")
      val fusedWithFilter = q.queryExecution.executedPlan.collect {
        case f: BoltFusedExec if f.boltPayload.contains("WHERE") => f
      }
      fusedWithFilter shouldBe empty
    }
    BoltSchema.unsupportedTypeReason(ByteType) should not be empty
    BoltSchema.unsupportedTypeReason(ShortType) should not be empty
    BoltSchema.unsupportedTypeReason(BinaryType) should not be empty
    idAttr.name shouldBe "id"
  }

  test("BoltSchema.outputMismatch detects type mismatches") {
    BoltSchema.outputMismatch(Seq(IntegerType), Seq(LongType)) should not be empty
    BoltSchema.outputMismatch(Seq(IntegerType), Seq(IntegerType)) shouldBe None
  }

  test("BoltGpuScanExec.doExecute throws UnsupportedOperationException") {
    val scan = BoltGpuScanExec("t", Seq(AttributeReference("id", IntegerType, nullable = false)()))
    intercept[UnsupportedOperationException] {
      scan.execute()
    }
  }
}
