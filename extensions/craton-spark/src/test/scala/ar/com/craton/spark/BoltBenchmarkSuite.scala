// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions.{avg, col, count, max, min, sum}

/**
 * Lightweight micro-benchmark harness measuring Scan+Filter+Project and GroupBy
 * wall-clock latency for Spark CPU (`spark.craton.bolt.enabled=false`) vs Craton Bolt (`true`).
 *
 * Defaults to 100,000 rows for fast `mvn test` execution; override row count with
 * `-Dcraton.bench.rows=10000000` (or `50000000`) for scaled GPU benchmarking.
 */
class BoltBenchmarkSuite extends SparkTestBase {

  private def benchRows: Int = {
    val raw = System.getProperty("craton.bench.rows", "100000")
    math.max(1000, raw.toInt)
  }

  private def timeMillis[T](label: String)(body: => T): (T, Double) = {
    val start = System.nanoTime()
    val res = body
    val elapsedMs = (System.nanoTime() - start) / 1e6
    info(f"$label: $elapsedMs%.2f ms")
    (res, elapsedMs)
  }

  test("Micro-benchmark: Scan+Filter+Project and GroupBy CPU vs Bolt", Benchmark) {
    val rows = benchRows

    val df: DataFrame = spark
      .range(0L, rows.toLong, 1L, numPartitions = 4)
      .select(
        col("id"),
        (col("id") % 100L).as("grp"),
        (col("id").cast("double") * 0.25).as("amount"))
      .cache()
    df.count() shouldBe rows.toLong

    try {
      // Warmup passes to trigger Spark WholeStageCodegen and Bolt GPU context/PTX module compilation
      withBoltEnabled(false) {
        df.filter(col("amount") > 500.0)
          .select(col("id"), (col("amount") * 1.21).as("taxed"))
          .count()
        df.groupBy(col("grp"))
          .agg(sum(col("amount")).as("total"), count(col("id")).as("cnt"))
          .collect()
      }
      withBoltEnabled(true) {
        df.filter(col("amount") > 500.0)
          .select(col("id"), (col("amount") * 1.21).as("taxed"))
          .count()
        df.groupBy(col("grp"))
          .agg(sum(col("amount")).as("total"), count(col("id")).as("cnt"))
          .collect()
      }

      val (cpuFilterCount, cpuFilterMs) = timeMillis(s"CPU Filter+Project ($rows rows)") {
        withBoltEnabled(false) {
          df.filter(col("amount") > 500.0)
            .select(col("id"), (col("amount") * 1.21).as("taxed"))
            .count()
        }
      }

      val (boltFilterCount, boltFilterMs) = timeMillis(s"Bolt Filter+Project ($rows rows)") {
        withBoltEnabled(true) {
          df.filter(col("amount") > 500.0)
            .select(col("id"), (col("amount") * 1.21).as("taxed"))
            .count()
        }
      }
      boltFilterCount shouldBe cpuFilterCount
      val filterSpeedup = cpuFilterMs / boltFilterMs
      info(f"Filter+Project Speedup: ${filterSpeedup}%.2fx (CPU ${cpuFilterMs}%.2f ms vs Bolt GPU ${boltFilterMs}%.2f ms)")

      val (cpuAggRows, cpuAggMs) = timeMillis(s"CPU GroupBy ($rows rows)") {
        withBoltEnabled(false) {
          df.groupBy(col("grp"))
            .agg(sum(col("amount")).as("total"), count(col("id")).as("cnt"))
            .collect()
            .sortBy(_.getLong(0))
        }
      }

      val (boltAggRows, boltAggMs) = timeMillis(s"Bolt GroupBy ($rows rows)") {
        withBoltEnabled(true) {
          df.groupBy(col("grp"))
            .agg(sum(col("amount")).as("total"), count(col("id")).as("cnt"))
            .collect()
            .sortBy(_.getLong(0))
        }
      }

      boltAggRows.length shouldBe cpuAggRows.length
      boltAggRows.zip(cpuAggRows).foreach { case (b, c) =>
        b.getLong(0) shouldBe c.getLong(0)
        b.getLong(2) shouldBe c.getLong(2)
        b.getDouble(1) shouldBe (c.getDouble(1) +- 1e-3 * math.max(1.0, math.abs(c.getDouble(1))))
      }
      val aggSpeedup = cpuAggMs / boltAggMs
      info(f"GroupBy Speedup: ${aggSpeedup}%.2fx (CPU ${cpuAggMs}%.2f ms vs Bolt GPU ${boltAggMs}%.2f ms)")
    } finally {
      df.unpersist()
    }
  }

  test("Scaled Benchmark: Filter + Project at 10M, 50M, 100M rows", Benchmark) {
    val scalePoints = Seq(10000000L, 50000000L, 100000000L)
    for (n <- scalePoints) {
      val numParts = if (n <= 10000000L) 8 else 16
      val df = spark
        .range(0L, n, 1L, numPartitions = numParts)
        .select(
          col("id"),
          (col("id") % 100L).as("grp"),
          (col("id").cast("double") * 0.25).as("amount"))
        .cache()
      df.count() shouldBe n

      try {
        // Warmup pass
        withBoltEnabled(false) {
          df.filter(col("amount") > 500.0)
            .select(col("id"), (col("amount") * 1.21).as("taxed"))
            .count()
        }
        withBoltEnabled(true) {
          df.filter(col("amount") > 500.0)
            .select(col("id"), (col("amount") * 1.21).as("taxed"))
            .count()
        }

        val (cpuCnt, cpuMs) = timeMillis(s"CPU Filter+Project ($n rows)") {
          withBoltEnabled(false) {
            df.filter(col("amount") > 500.0)
              .select(col("id"), (col("amount") * 1.21).as("taxed"))
              .count()
          }
        }

        val (boltCnt, boltMs) = timeMillis(s"Bolt GPU Filter+Project ($n rows)") {
          withBoltEnabled(true) {
            df.filter(col("amount") > 500.0)
              .select(col("id"), (col("amount") * 1.21).as("taxed"))
              .count()
          }
        }

        boltCnt shouldBe cpuCnt
        val speedup = cpuMs / boltMs
        info(f"=== SCALE $n%,d ROWS ===> CPU ${cpuMs}%.2f ms vs Bolt GPU ${boltMs}%.2f ms -> ${speedup}%.2fx speedup")
        assert(boltCnt > 0)
      } finally {
        df.unpersist()
      }
    }
  }
}
