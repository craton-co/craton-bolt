// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import java.math.{BigDecimal => JBigDecimal}
import java.nio.file.{Files, Path}

import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.execution.SparkPlan
import org.scalatest.{BeforeAndAfterAll, Suite}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import ar.com.craton.spark.exec.BoltFusedExec

/**
 * Shared SparkSession test harness configuring `BoltSparkPlugin` and providing
 * deterministic differential answer checks (`NULL`, `NaN`, `-0.0`, `Decimal`).
 */
trait SparkTestBase extends AnyFunSuite with Matchers with BeforeAndAfterAll {
  this: Suite =>

  protected def sparkThreads: Int = 2

  protected def extraSparkConfs: Map[String, String] = Map.empty

  private var _spark: SparkSession = _
  private var _warehouseDir: Path = _

  protected def spark: SparkSession = {
    if (_spark == null) {
      throw new IllegalStateException("SparkSession is not initialized")
    }
    _spark
  }

  override protected def beforeAll(): Unit = {
    super.beforeAll()
    _warehouseDir = Files.createTempDirectory("bolt-spark-warehouse-")
    val builder = SparkSession
      .builder()
      .appName(getClass.getSimpleName.stripSuffix("$"))
      .master(s"local[$sparkThreads]")
      .config("spark.plugins", classOf[BoltSparkPlugin].getName)
      .config("spark.ui.enabled", "false")
      .config("spark.sql.shuffle.partitions", "4")
      .config(
        "spark.sql.optimizer.excludedRules",
        "org.apache.spark.sql.catalyst.optimizer.ConvertToLocalRelation")
      .config("spark.memory.offHeap.enabled", "true")
      .config("spark.memory.offHeap.size", "1g")
      .config("spark.sql.warehouse.dir", _warehouseDir.toUri.toString)
      .config("spark.sql.session.timeZone", "UTC")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.driver.bindAddress", "127.0.0.1")

    extraSparkConfs.foreach { case (k, v) => builder.config(k, v) }
    _spark = builder.getOrCreate()
    _spark.sparkContext.setLogLevel("WARN")
  }

  override protected def afterAll(): Unit = {
    try {
      if (_spark != null) {
        _spark.stop()
        _spark = null
      }
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      if (_warehouseDir != null) {
        deleteRecursively(_warehouseDir)
        _warehouseDir = null
      }
    } finally {
      super.afterAll()
    }
  }

  private def deleteRecursively(path: Path): Unit = {
    if (Files.exists(path)) {
      if (Files.isDirectory(path)) {
        val stream = Files.list(path)
        try {
          val it = stream.iterator()
          while (it.hasNext) {
            deleteRecursively(it.next())
          }
        } finally {
          stream.close()
        }
      }
      Files.deleteIfExists(path)
    }
  }

  protected def withBoltEnabled[T](enabled: Boolean)(body: => T): T = {
    withSqlConf(BoltConf.ENABLED_KEY -> enabled.toString)(body)
  }

  protected def withSqlConf[T](entries: (String, String)*)(body: => T): T = {
    val previous = entries.map { case (k, _) => k -> spark.conf.getOption(k) }
    entries.foreach { case (k, v) => spark.conf.set(k, v) }
    try {
      body
    } finally {
      previous.foreach {
        case (k, Some(v)) => spark.conf.set(k, v)
        case (k, None)    => spark.conf.unset(k)
      }
    }
  }

  protected def executedPlan(df: DataFrame): SparkPlan =
    df.queryExecution.executedPlan

  protected def hasBoltFusedExec(df: DataFrame): Boolean = {
    def findBolt(plan: SparkPlan): Boolean = {
      if (plan.isInstanceOf[BoltFusedExec]) {
        true
      } else {
        val extraChildren = plan match {
          case a: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec =>
            Seq(if (a.isFinalPlan) a.executedPlan else a.initialPlan)
          case q: org.apache.spark.sql.execution.adaptive.QueryStageExec =>
            Seq(q.plan)
          case _ =>
            Nil
        }
        (plan.children ++ extraChildren).exists(findBolt)
      }
    }
    findBolt(executedPlan(df))
  }

  /**
   * Compares two DataFrames for multiset row equality after sorting, handling
   * `NULL`, `Float`/`Double` `NaN` and `-0.0`, and `BigDecimal` scale differences.
   */
  protected def checkAnswer(
      actualDf: DataFrame,
      expectedDf: DataFrame,
      preserveOrder: Boolean = false): Unit = {
    val actualRows = actualDf.collect().toSeq
    val expectedRows = expectedDf.collect().toSeq

    withClue(
      s"Row count mismatch: actual=${actualRows.size}, expected=${expectedRows.size}\n" +
        s"Actual plan:\n${executedPlan(actualDf)}\nExpected plan:\n${executedPlan(expectedDf)}\n") {
      actualRows.size shouldBe expectedRows.size
    }

    val actualOrdered = if (preserveOrder) actualRows else actualRows.sortWith(rowLessThan)
    val expectedOrdered = if (preserveOrder) expectedRows else expectedRows.sortWith(rowLessThan)

    actualOrdered.zip(expectedOrdered).zipWithIndex.foreach { case ((a, e), idx) =>
      if (!rowsEqual(a, e)) {
        fail(
          s"Row mismatch at index $idx:\n  actual:   $a\n  expected: $e\n" +
            s"Actual plan:\n${executedPlan(actualDf)}")
      }
    }
  }

  private def rowsEqual(a: Row, b: Row): Boolean = {
    if (a.length != b.length) return false
    var i = 0
    while (i < a.length) {
      if (!valuesEqual(a.get(i), b.get(i))) return false
      i += 1
    }
    true
  }

  private def valuesEqual(a: Any, b: Any): Boolean = (a, b) match {
    case (null, null) => true
    case (null, _) | (_, null) => false
    case (x: Float, y: Float) =>
      if (x.isNaN && y.isNaN) true
      else if (x.isNaN || y.isNaN) false
      else if (x == 0.0f && y == 0.0f) true
      else if (x.isInfinite || y.isInfinite) x == y
      else math.abs(x - y) <= math.max(1e-5f, 1e-5f * math.max(math.abs(x), math.abs(y)))
    case (x: Double, y: Double) =>
      if (x.isNaN && y.isNaN) true
      else if (x.isNaN || y.isNaN) false
      else if (x == 0.0d && y == 0.0d) true
      else if (x.isInfinite || y.isInfinite) x == y
      else math.abs(x - y) <= math.max(1e-9d, 1e-9d * math.max(math.abs(x), math.abs(y)))
    case (x: JBigDecimal, y: JBigDecimal) =>
      x.compareTo(y) == 0
    case (x: scala.math.BigDecimal, y: scala.math.BigDecimal) =>
      x.bigDecimal.compareTo(y.bigDecimal) == 0
    case (x: Array[Byte], y: Array[Byte]) =>
      java.util.Arrays.equals(x, y)
    case (x: Row, y: Row) =>
      rowsEqual(x, y)
    case (x: Seq[_], y: Seq[_]) =>
      x.length == y.length && x.zip(y).forall { case (l, r) => valuesEqual(l, r) }
    case (x, y) =>
      x == y
  }

  private def rowLessThan(a: Row, b: Row): Boolean =
    compareRows(a, b) < 0

  private def compareRows(a: Row, b: Row): Int = {
    val len = math.min(a.length, b.length)
    var i = 0
    while (i < len) {
      val cmp = compareValues(a.get(i), b.get(i))
      if (cmp != 0) return cmp
      i += 1
    }
    Integer.compare(a.length, b.length)
  }

  private def compareValues(a: Any, b: Any): Int = (a, b) match {
    case (null, null) => 0
    case (null, _)    => -1
    case (_, null)    => 1
    case (x: Boolean, y: Boolean) => java.lang.Boolean.compare(x, y)
    case (x: Byte, y: Byte)       => java.lang.Byte.compare(x, y)
    case (x: Short, y: Short)     => java.lang.Short.compare(x, y)
    case (x: Int, y: Int)         => java.lang.Integer.compare(x, y)
    case (x: Long, y: Long)       => java.lang.Long.compare(x, y)
    case (x: Float, y: Float) =>
      val nx = if (x == 0.0f) 0.0f else x
      val ny = if (y == 0.0f) 0.0f else y
      java.lang.Float.compare(nx, ny)
    case (x: Double, y: Double) =>
      val nx = if (x == 0.0d) 0.0d else x
      val ny = if (y == 0.0d) 0.0d else y
      java.lang.Double.compare(nx, ny)
    case (x: JBigDecimal, y: JBigDecimal) =>
      x.compareTo(y)
    case (x: scala.math.BigDecimal, y: scala.math.BigDecimal) =>
      x.bigDecimal.compareTo(y.bigDecimal)
    case (x: java.sql.Date, y: java.sql.Date) =>
      x.compareTo(y)
    case (x: java.sql.Timestamp, y: java.sql.Timestamp) =>
      x.compareTo(y)
    case (x: String, y: String) =>
      x.compareTo(y)
    case (x: Array[Byte], y: Array[Byte]) =>
      val len = math.min(x.length, y.length)
      var i = 0
      var cmp = 0
      while (i < len && cmp == 0) {
        cmp = Integer.compare(x(i) & 0xff, y(i) & 0xff)
        i += 1
      }
      if (cmp != 0) cmp else Integer.compare(x.length, y.length)
    case (x: Seq[_], y: Seq[_]) =>
      val len = math.min(x.length, y.length)
      var i = 0
      var cmp = 0
      while (i < len && cmp == 0) {
        cmp = compareValues(x(i), y(i))
        i += 1
      }
      if (cmp != 0) cmp else Integer.compare(x.length, y.length)
    case (x: Row, y: Row) =>
      compareRows(x, y)
    case (x, y) =>
      String.valueOf(x).compareTo(String.valueOf(y))
  }
}
