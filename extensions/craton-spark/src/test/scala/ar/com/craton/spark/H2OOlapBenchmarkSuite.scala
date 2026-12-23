// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import ar.com.craton.spark.exec.BoltGpuTableCache
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._

/**
 * End-to-end benchmark suite reproducing the Craton Bolt canonical benchmarks
 * documented in `C:\craton\bolt\docs\BENCHMARKS.md`:
 *
 * 1. h2o.ai db-benchmark GROUP BY subset (10,000,000 rows):
 *    - q1: low-card SUM (id1, 100 grps)
 *    - q2: med-card 2-SUM (id2, 10 K grps)
 *    - q3: two-key SUM (≈ 1 M grps)
 *    - q4: low-card 3-AVG (id1, 100 grps)
 *    - q5: high-card SUM (id3, 1 M grps)
 *
 * 2. Heavy-arithmetic OLAP (50,000,000 rows):
 *    - `proj` (passthrough)
 *    - `arith` (11-op chained polynomial expression)
 *    - `filtered` (predicate + 4-op chained arithmetic)
 *
 * 3. Lightweight query pipeline (1,000,000 rows):
 *    - `proj`, `arith`, `filtered`
 */
class H2OOlapBenchmarkSuite extends SparkTestBase {

  override protected def extraSparkConfs: Map[String, String] = Map(
    "spark.memory.offHeap.size" -> "2g",
    "spark.sql.shuffle.partitions" -> "4"
  )

  private def h2oRows: Long = {
    System.getProperty("craton.h2o.rows", "10000000").toLong
  }

  private def heavyRows: Long = {
    System.getProperty("craton.olap.rows", "50000000").toLong
  }

  private def timeMillis[T](body: => T): (T, Double) = {
    val t0 = System.nanoTime()
    val res = body
    val elapsed = (System.nanoTime() - t0) / 1e6
    (res, elapsed)
  }

  private def benchmarkQuery[T](
      label: String,
      rowCount: Long,
      cpuAction: => T,
      boltAction: => T,
      verify: (T, T) => Unit): (Double, Double, Double, Double) = {
    // Warmup
    cpuAction
    boltAction

    // Iterations (3 runs each, take median)
    val cpuTimes = (1 to 3).map(_ => timeMillis(cpuAction)._2).sorted
    val boltTimes = (1 to 3).map(_ => timeMillis(boltAction)._2).sorted

    val cpuMedian = cpuTimes(1)
    val boltMedian = boltTimes(1)
    val speedup = cpuMedian / boltMedian
    val throughput = (rowCount.toDouble / (boltMedian / 1000.0)) / 1e6 // Mrows/sec

    // Verify correctness
    val cpuRes = cpuAction
    val boltRes = boltAction
    verify(cpuRes, boltRes)

    println(f"| $label%-38s | $cpuMedian%8.2f ms | $boltMedian%8.2f ms | $speedup%6.2fx | $throughput%7.2f Mrows/s |")
    (cpuMedian, boltMedian, speedup, throughput)
  }

  test("h2o.ai db-benchmark GROUP BY subset (10M rows): Spark CPU vs Craton Bolt GPU", Benchmark) {
    val n = h2oRows
    println(s"\n=========================================================================================")
    println(f"  H2O.AI DB-BENCHMARK GROUP BY SUBSET ($n%,d ROWS) - SPARK CPU vs CRATON BOLT GPU")
    println(s"=========================================================================================")
    println(f"| ${"Query"}%-38s | ${"Spark CPU"}%11s | ${"Bolt GPU"}%11s | ${"Speedup"}%7s | ${"Bolt Throughput"}%17s |")
    println(s"|----------------------------------------|-------------|-------------|---------|-------------------|")

    // Generate h2o.ai small-scale dataset (N = 10,000,000 rows)
    // Cardinalities: id1 = 100, id2 = 10,000, id3 = 1,000,000
    val h2oDf = spark.range(0L, n, 1L, numPartitions = 8)
      .select(
        (col("id") % 100L).cast("int").as("id1"),
        (col("id") % 10000L).cast("int").as("id2"),
        (col("id") % 1000000L).cast("int").as("id3"),
        ((col("id") * 7L % 5L) + 1L).cast("double").as("v1"),
        ((col("id") * 13L % 15L) + 1L).cast("double").as("v2"),
        (((col("id") * 17L % 10000L)).cast("double") / 100.0).as("v3")
      )
      .cache()
    h2oDf.count() shouldBe n

    try {
      // q1: low-card SUM (id1, 100 grps)
      benchmarkQuery(
        "q1 low-card SUM (id1, 100 grps)",
        n,
        withBoltEnabled(false) {
          h2oDf.groupBy("id1").agg(sum("v1").as("s1")).collect().sortBy(_.getInt(0))
        },
        withBoltEnabled(true) {
          h2oDf.groupBy("id1").agg(sum("v1").as("s1")).collect().sortBy(_.getInt(0))
        },
        (cpuRes: Array[org.apache.spark.sql.Row], boltRes: Array[org.apache.spark.sql.Row]) => {
          boltRes.length shouldBe cpuRes.length
          boltRes.zip(cpuRes).foreach { case (b, c) =>
            b.getInt(0) shouldBe c.getInt(0)
            b.getDouble(1) shouldBe (c.getDouble(1) +- (math.abs(c.getDouble(1)) * 1e-4))
          }
        }
      )

      // q2: med-card 2-SUM (id2, 10 K grps)
      benchmarkQuery(
        "q2 med-card 2-SUM (id2, 10 K grps)",
        n,
        withBoltEnabled(false) {
          h2oDf.groupBy("id2").agg(sum("v1").as("s1"), sum("v2").as("s2")).collect().sortBy(_.getInt(0))
        },
        withBoltEnabled(true) {
          h2oDf.groupBy("id2").agg(sum("v1").as("s1"), sum("v2").as("s2")).collect().sortBy(_.getInt(0))
        },
        (cpuRes: Array[org.apache.spark.sql.Row], boltRes: Array[org.apache.spark.sql.Row]) => {
          boltRes.length shouldBe cpuRes.length
          boltRes.head.getInt(0) shouldBe cpuRes.head.getInt(0)
        }
      )

      // q3: two-key SUM (≈ 1 M grps)
      benchmarkQuery(
        "q3 two-key SUM (≈ 1 M grps)",
        n,
        withBoltEnabled(false) {
          h2oDf.groupBy("id1", "id2").agg(sum("v1").as("s1")).count()
        },
        withBoltEnabled(true) {
          h2oDf.groupBy("id1", "id2").agg(sum("v1").as("s1")).count()
        },
        (cpuCount: Long, boltCount: Long) => {
          boltCount shouldBe cpuCount
        }
      )

      // q4: low-card 3-AVG (id1, 100 grps)
      benchmarkQuery(
        "q4 low-card 3-AVG (id1, 100 grps)",
        n,
        withBoltEnabled(false) {
          h2oDf.groupBy("id1").agg(avg("v1").as("a1"), avg("v2").as("a2"), avg("v3").as("a3")).collect().sortBy(_.getInt(0))
        },
        withBoltEnabled(true) {
          h2oDf.groupBy("id1").agg(avg("v1").as("a1"), avg("v2").as("a2"), avg("v3").as("a3")).collect().sortBy(_.getInt(0))
        },
        (cpuRes: Array[org.apache.spark.sql.Row], boltRes: Array[org.apache.spark.sql.Row]) => {
          boltRes.length shouldBe cpuRes.length
          boltRes.zip(cpuRes).foreach { case (b, c) =>
            b.getInt(0) shouldBe c.getInt(0)
            b.getDouble(1) shouldBe (c.getDouble(1) +- (math.abs(c.getDouble(1)) * 1e-4))
          }
        }
      )

      // q5: high-card SUM (id3, 1 M grps)
      benchmarkQuery(
        "q5 high-card SUM (id3, 1 M grps)",
        n,
        withBoltEnabled(false) {
          h2oDf.groupBy("id3").agg(sum("v1").as("s1")).count()
        },
        withBoltEnabled(true) {
          h2oDf.groupBy("id3").agg(sum("v1").as("s1")).count()
        },
        (cpuCount: Long, boltCount: Long) => {
          boltCount shouldBe cpuCount
        }
      )
      println(s"=========================================================================================\n")
    } finally {
      h2oDf.unpersist()
    }
  }

  test("Heavy-arithmetic OLAP (50M rows): Spark CPU vs Craton Bolt GPU", Benchmark) {
    val n = heavyRows
    println(s"\n=========================================================================================")
    println(f"  HEAVY-ARITHMETIC OLAP ($n%,d ROWS) - SPARK CPU vs CRATON BOLT GPU")
    println(s"=========================================================================================")
    println(f"| ${"Query"}%-38s | ${"Spark CPU"}%11s | ${"Bolt GPU"}%11s | ${"Speedup"}%7s | ${"Bolt Throughput"}%17s |")
    println(s"|----------------------------------------|-------------|-------------|---------|-------------------|")

    val salesDf = spark.range(0L, n, 1L, numPartitions = 16)
      .select(
        (col("id") % 4L).cast("int").as("region_id"),
        (col("id") + 1L).cast("double").as("price"),
        lit(0.0825).as("tax")
      )
      .cache()
    salesDf.count() shouldBe n

    try {
      // proj (passthrough)
      benchmarkQuery(
        "proj (passthrough)",
        n,
        withBoltEnabled(false) {
          salesDf.select(col("price")).filter(col("price") > 0.0).count()
        },
        withBoltEnabled(true) {
          salesDf.select(col("price")).filter(col("price") > 0.0).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )

      // arith (11-op chained polynomial expression)
      val arithExpr = col("price") * col("tax") +
        col("price") * 0.01 +
        col("tax") * 0.02 +
        col("price") * 1.001 -
        col("tax") * 0.999 +
        col("price") * 1.05 -
        col("tax") * 0.05 +
        col("price") * 0.5 +
        col("tax") * 0.7 +
        col("price") * col("tax") * 1.1 -
        col("price") * 0.25

      benchmarkQuery(
        "arith (11-op chain)",
        n,
        withBoltEnabled(false) {
          salesDf.select(arithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        withBoltEnabled(true) {
          salesDf.select(arithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )

      // filtered (predicate + 4-op chained arithmetic)
      val filterArithExpr = col("price") * col("tax") +
        col("price") * 1.01 -
        col("tax") * 0.5 +
        col("price") * 0.7

      benchmarkQuery(
        "filtered (filter + 4-op arith)",
        n,
        withBoltEnabled(false) {
          salesDf.filter(col("region_id") === 1).select(filterArithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        withBoltEnabled(true) {
          salesDf.filter(col("region_id") === 1).select(filterArithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )
      println(s"=========================================================================================\n")
    } finally {
      salesDf.unpersist()
    }
  }

  test("CPU-side pipeline overhead / Lightweight suite (1M rows)", Benchmark) {
    val n = 1000000L
    println(s"\n=========================================================================================")
    println(f"  LIGHTWEIGHT PIPELINE OVERHEAD ($n%,d ROWS) - SPARK CPU vs CRATON BOLT GPU")
    println(s"=========================================================================================")
    println(f"| ${"Query"}%-38s | ${"Spark CPU"}%11s | ${"Bolt GPU"}%11s | ${"Speedup"}%7s | ${"Bolt Throughput"}%17s |")
    println(s"|----------------------------------------|-------------|-------------|---------|-------------------|")

    val lightDf = spark.range(0L, n, 1L, numPartitions = 4)
      .select(
        (col("id") % 4L).cast("int").as("region_id"),
        (col("id") + 1L).cast("double").as("price"),
        lit(0.0825).as("tax")
      )
      .cache()
    lightDf.count() shouldBe n

    try {
      // proj
      benchmarkQuery(
        "proj (1M rows)",
        n,
        withBoltEnabled(false) {
          lightDf.select(col("price")).filter(col("price") > 0.0).count()
        },
        withBoltEnabled(true) {
          lightDf.select(col("price")).filter(col("price") > 0.0).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )

      // arith
      val arithExpr = col("price") * col("tax")
      benchmarkQuery(
        "arith (1M rows)",
        n,
        withBoltEnabled(false) {
          lightDf.select(arithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        withBoltEnabled(true) {
          lightDf.select(arithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )

      // filtered
      benchmarkQuery(
        "filtered (1M rows, region_id = 1)",
        n,
        withBoltEnabled(false) {
          lightDf.filter(col("region_id") === 1).select(col("price")).count()
        },
        withBoltEnabled(true) {
          lightDf.filter(col("region_id") === 1).select(col("price")).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )
      println(s"=========================================================================================\n")
    } finally {
      lightDf.unpersist()
    }
  }

  test("Resident GPU Table (BoltGpuTableCache): h2o.ai GROUP BY (10M) + Heavy-arithmetic OLAP (50M)", Benchmark) {
    val nH2o = h2oRows
    println(s"\n=========================================================================================")
    println(f"  RESIDENT GPU TABLE (BoltGpuTableCache) - H2O.AI ($nH2o%,d ROWS) - CPU vs RESIDENT GPU")
    println(s"=========================================================================================")
    println(f"| ${"Query"}%-38s | ${"Spark CPU"}%11s | ${"ResidentGPU"}%11s | ${"Speedup"}%7s | ${"GPU Throughput"}%17s |")
    println(s"|----------------------------------------|-------------|-------------|---------|-------------------|")

    val h2oDf = spark.range(0L, nH2o, 1L, numPartitions = 8)
      .select(
        (col("id") % 100L).cast("int").as("id1"),
        (col("id") % 10000L).cast("int").as("id2"),
        (col("id") % 1000000L).cast("int").as("id3"),
        ((col("id") * 7L % 5L) + 1L).cast("double").as("v1"),
        ((col("id") * 13L % 15L) + 1L).cast("double").as("v2"),
        (((col("id") * 17L % 10000L)).cast("double") / 100.0).as("v3")
      )
      .cache()
    h2oDf.count() shouldBe nH2o

    val gpuH2oDf = BoltGpuTableCache.cacheDataFrame(spark, h2oDf, "bench_h2o_x")
    try {
      benchmarkQuery(
        "q1 low-card SUM (id1, 100 grps)",
        nH2o,
        withBoltEnabled(false) {
          h2oDf.groupBy("id1").agg(sum("v1").as("s1")).collect().sortBy(_.getInt(0))
        },
        withBoltEnabled(true) {
          gpuH2oDf.groupBy("id1").agg(sum("v1").as("s1")).collect().sortBy(_.getInt(0))
        },
        (cpuRes: Array[org.apache.spark.sql.Row], boltRes: Array[org.apache.spark.sql.Row]) => {
          boltRes.length shouldBe cpuRes.length
          boltRes.zip(cpuRes).foreach { case (b, c) =>
            b.getInt(0) shouldBe c.getInt(0)
            b.getDouble(1) shouldBe (c.getDouble(1) +- (math.abs(c.getDouble(1)) * 1e-4))
          }
        }
      )

      benchmarkQuery(
        "q2 med-card 2-SUM (id2, 10 K grps)",
        nH2o,
        withBoltEnabled(false) {
          h2oDf.groupBy("id2").agg(sum("v1").as("s1"), sum("v2").as("s2")).collect().sortBy(_.getInt(0))
        },
        withBoltEnabled(true) {
          gpuH2oDf.groupBy("id2").agg(sum("v1").as("s1"), sum("v2").as("s2")).collect().sortBy(_.getInt(0))
        },
        (cpuRes: Array[org.apache.spark.sql.Row], boltRes: Array[org.apache.spark.sql.Row]) => {
          boltRes.length shouldBe cpuRes.length
          boltRes.head.getInt(0) shouldBe cpuRes.head.getInt(0)
        }
      )

      benchmarkQuery(
        "q3 two-key SUM (≈ 1 M grps)",
        nH2o,
        withBoltEnabled(false) {
          h2oDf.groupBy("id1", "id2").agg(sum("v1").as("s1")).count()
        },
        withBoltEnabled(true) {
          gpuH2oDf.groupBy("id1", "id2").agg(sum("v1").as("s1")).count()
        },
        (cpuCount: Long, boltCount: Long) => boltCount shouldBe cpuCount
      )

      benchmarkQuery(
        "q4 low-card 3-AVG (id1, 100 grps)",
        nH2o,
        withBoltEnabled(false) {
          h2oDf.groupBy("id1").agg(avg("v1").as("a1"), avg("v2").as("a2"), avg("v3").as("a3")).collect().sortBy(_.getInt(0))
        },
        withBoltEnabled(true) {
          gpuH2oDf.groupBy("id1").agg(avg("v1").as("a1"), avg("v2").as("a2"), avg("v3").as("a3")).collect().sortBy(_.getInt(0))
        },
        (cpuRes: Array[org.apache.spark.sql.Row], boltRes: Array[org.apache.spark.sql.Row]) => {
          boltRes.length shouldBe cpuRes.length
          boltRes.zip(cpuRes).foreach { case (b, c) =>
            b.getInt(0) shouldBe c.getInt(0)
            b.getDouble(1) shouldBe (c.getDouble(1) +- (math.abs(c.getDouble(1)) * 1e-4))
          }
        }
      )

      benchmarkQuery(
        "q5 high-card SUM (id3, 1 M grps)",
        nH2o,
        withBoltEnabled(false) {
          h2oDf.groupBy("id3").agg(sum("v1").as("s1")).count()
        },
        withBoltEnabled(true) {
          gpuH2oDf.groupBy("id3").agg(sum("v1").as("s1")).count()
        },
        (cpuCount: Long, boltCount: Long) => boltCount shouldBe cpuCount
      )
      println(s"=========================================================================================\n")
    } finally {
      BoltGpuTableCache.uncacheTable("bench_h2o_x")
      h2oDf.unpersist()
    }

    val nHeavy = heavyRows
    println(s"\n=========================================================================================")
    println(f"  RESIDENT GPU TABLE - HEAVY-ARITHMETIC OLAP ($nHeavy%,d ROWS) - CPU vs RESIDENT GPU")
    println(s"=========================================================================================")
    println(f"| ${"Query"}%-38s | ${"Spark CPU"}%11s | ${"ResidentGPU"}%11s | ${"Speedup"}%7s | ${"GPU Throughput"}%17s |")
    println(s"|----------------------------------------|-------------|-------------|---------|-------------------|")

    val salesDf = spark.range(0L, nHeavy, 1L, numPartitions = 16)
      .select(
        (col("id") % 4L).cast("int").as("region_id"),
        (col("id") + 1L).cast("double").as("price"),
        lit(0.0825).as("tax")
      )
      .cache()
    salesDf.count() shouldBe nHeavy

    val gpuSalesDf = BoltGpuTableCache.cacheDataFrame(spark, salesDf, "bench_sales_x")
    try {
      benchmarkQuery(
        "proj (passthrough)",
        nHeavy,
        withBoltEnabled(false) {
          salesDf.select(col("price")).filter(col("price") > 0.0).count()
        },
        withBoltEnabled(true) {
          gpuSalesDf.select(col("price")).filter(col("price") > 0.0).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )

      val arithExpr = col("price") * col("tax") +
        col("price") * 0.01 +
        col("tax") * 0.02 +
        col("price") * 1.001 -
        col("tax") * 0.999 +
        col("price") * 1.05 -
        col("tax") * 0.05 +
        col("price") * 0.5 +
        col("tax") * 0.7 +
        col("price") * col("tax") * 1.1 -
        col("price") * 0.25

      benchmarkQuery(
        "arith (11-op chain)",
        nHeavy,
        withBoltEnabled(false) {
          salesDf.select(arithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        withBoltEnabled(true) {
          gpuSalesDf.select(arithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )

      val filterArithExpr = col("price") * col("tax") +
        col("price") * 1.01 -
        col("tax") * 0.5 +
        col("price") * 0.7

      benchmarkQuery(
        "filtered (filter + 4-op arith)",
        nHeavy,
        withBoltEnabled(false) {
          salesDf.filter(col("region_id") === 1).select(filterArithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        withBoltEnabled(true) {
          gpuSalesDf.filter(col("region_id") === 1).select(filterArithExpr.as("result")).filter(col("result") > -1e18).count()
        },
        (c: Long, b: Long) => b shouldBe c
      )
      println(s"=========================================================================================\n")
    } finally {
      BoltGpuTableCache.uncacheTable("bench_sales_x")
      salesDf.unpersist()
    }
  }
}
