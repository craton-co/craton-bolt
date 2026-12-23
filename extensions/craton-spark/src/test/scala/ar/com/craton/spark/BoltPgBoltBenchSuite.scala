// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import ar.com.craton.spark.exec.BoltGpuTableCache
import org.apache.spark.sql.{DataFrame, Row}
import org.apache.spark.sql.functions._

/**
 * Reproduces the `bolt` (`benches/compute_benchmarks.rs`) and `pg-bolt`
 * (`docs/BENCHMARKS.md`, `examples/bolt_sales_bench.rs`) benchmark suites:
 *
 * 1. Compute-Bound Expressions (`c1_fma_sum` .. `c6_poly12_sum`, 10M rows, Float64)
 * 2. 14-Column Sales OLAP Suite (`q1` .. `q7`, 10M rows, Int32/Float32/Float64/Decimal(10,4))
 *
 * Benchmarks both Streaming (`BoltFusedExec`) and Resident (`BoltGpuTableCache`)
 * against Spark CPU (`spark.craton.bolt.enabled=false`).
 */
class BoltPgBoltBenchSuite extends SparkTestBase {

  override protected def extraSparkConfs: Map[String, String] = Map(
    "spark.memory.offHeap.size" -> "2g",
    "spark.sql.shuffle.partitions" -> "4"
  )

  private def benchRows: Long =
    System.getProperty("craton.pgbench.rows", "10000000").toLong

  private def timeMillis[T](body: => T): (T, Double) = {
    val t0 = System.nanoTime()
    val res = body
    val elapsed = (System.nanoTime() - t0) / 1e6
    (res, elapsed)
  }

  private def runBench[T](
      label: String,
      rowCount: Long,
      cpuAction: => T,
      gpuAction: => T,
      verify: (T, T) => Unit): Unit = {
    val cpuWarm = cpuAction
    val gpuWarm = gpuAction
    verify(cpuWarm, gpuWarm)

    val cpuTimes = (1 to 3).map(_ => timeMillis(cpuAction)._2).sorted
    val gpuTimes = (1 to 3).map(_ => timeMillis(gpuAction)._2).sorted

    val cpuMed = cpuTimes(1)
    val gpuMed = gpuTimes(1)
    val speedup = cpuMed / gpuMed
    val throughput = (rowCount.toDouble / (gpuMed / 1000.0)) / 1e6

    println(f"| $label%-34s | $cpuMed%8.2f ms | $gpuMed%8.2f ms | $speedup%6.2fx | $throughput%7.2f Mrows/s |")
  }

  private def approxEqual(actual: Double, expected: Double): Unit = {
    val tol = math.max(1e-3, math.abs(expected) * 1e-4)
    actual shouldBe (expected +- tol)
  }

  test("bolt compute_benchmarks (c1..c6, 10M rows): Spark CPU vs Streaming & Resident Bolt GPU", Benchmark) {
    val n = benchRows
    val df: DataFrame = spark.range(0L, n, 1L, numPartitions = 8)
      .select(
        (((col("id") * 2654435761L) % 1000000L).cast("double") / 1000000.0).as("a"),
        (((col("id") * 106023L) % 1000000L).cast("double") / 1000000.0).as("b"),
        (((col("id") * 2246822519L) % 1000000L).cast("double") / 1000000.0).as("c"),
        (((col("id") * 3266489917L) % 1000000L).cast("double") / 1000000.0).as("d")
      )
      .cache()
    df.count() shouldBe n

    val gpuDf = BoltGpuTableCache.cacheDataFrame(spark, df, "bench_compute")
    try {
      def runComputeSuite(title: String, targetDf: DataFrame): Unit = {
        println(s"\n=========================================================================================")
        println(f"  $title ($n%,d ROWS)")
        println(s"=========================================================================================")
        println(f"| ${"Query"}%-34s | ${"Spark CPU"}%11s | ${"Bolt GPU"}%11s | ${"Speedup"}%7s | ${"Bolt Throughput"}%17s |")
        println(s"|------------------------------------|-------------|-------------|---------|-------------------|")

        // c1_fma_sum: SUM(a*b + c*d)
        runBench(
          "c1_fma_sum",
          n,
          withBoltEnabled(false) {
            df.agg(sum(col("a") * col("b") + col("c") * col("d"))).collect().head.getDouble(0)
          },
          withBoltEnabled(true) {
            targetDf.agg(sum(col("a") * col("b") + col("c") * col("d"))).collect().head.getDouble(0)
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )

        // c2_poly4_sum: SUM(a*a*a*a - a*a*a + a*a)
        val a = col("a")
        runBench(
          "c2_poly4_sum",
          n,
          withBoltEnabled(false) {
            df.agg(sum(a * a * a * a - a * a * a + a * a)).collect().head.getDouble(0)
          },
          withBoltEnabled(true) {
            targetDf.agg(sum(a * a * a * a - a * a * a + a * a)).collect().head.getDouble(0)
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )

        // c3_sphere_filter_sum: SUM(a) WHERE a*a + b*b + c*c < 1.0
        runBench(
          "c3_sphere_filter_sum",
          n,
          withBoltEnabled(false) {
            df.filter(col("a") * col("a") + col("b") * col("b") + col("c") * col("c") < 1.0)
              .agg(sum("a")).collect().head.getDouble(0)
          },
          withBoltEnabled(true) {
            targetDf.filter(col("a") * col("a") + col("b") * col("b") + col("c") * col("c") < 1.0)
              .agg(sum("a")).collect().head.getDouble(0)
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )

        // c4_weighted_sum: SUM(a*0.4 + b*0.3 + c*0.2 + d*0.1)
        runBench(
          "c4_weighted_sum",
          n,
          withBoltEnabled(false) {
            df.agg(sum(col("a") * 0.4 + col("b") * 0.3 + col("c") * 0.2 + col("d") * 0.1))
              .collect().head.getDouble(0)
          },
          withBoltEnabled(true) {
            targetDf.agg(sum(col("a") * 0.4 + col("b") * 0.3 + col("c") * 0.2 + col("d") * 0.1))
              .collect().head.getDouble(0)
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )

        // c5_filtered_fma_sum: SUM(a*b) WHERE c*c + d*d < 0.5
        runBench(
          "c5_filtered_fma_sum",
          n,
          withBoltEnabled(false) {
            df.filter(col("c") * col("c") + col("d") * col("d") < 0.5)
              .agg(sum(col("a") * col("b"))).collect().head.getDouble(0)
          },
          withBoltEnabled(true) {
            targetDf.filter(col("c") * col("c") + col("d") * col("d") < 0.5)
              .agg(sum(col("a") * col("b"))).collect().head.getDouble(0)
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )

        // c6_poly12_sum: degree-12 Horner polynomial of a
        val coeffs = Seq(0.13, 0.11, 0.17, 0.19, 0.23, 0.29, 0.31, 0.37, 0.41, 0.43, 0.47, 0.53, 0.59)
        val poly12 = coeffs.tail.foldLeft(lit(coeffs.head)) { (acc, coef) => acc * col("a") + lit(coef) }
        runBench(
          "c6_poly12_sum",
          n,
          withBoltEnabled(false) {
            df.agg(sum(poly12)).collect().head.getDouble(0)
          },
          withBoltEnabled(true) {
            targetDf.agg(sum(poly12)).collect().head.getDouble(0)
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )
        println(s"=========================================================================================\n")
      }

      runComputeSuite("COMPUTE_BENCHMARKS STREAMING - SPARK CPU vs CRATON BOLT GPU", df)
      runComputeSuite("COMPUTE_BENCHMARKS RESIDENT - SPARK CPU vs RESIDENT BOLT GPU", gpuDf)
    } finally {
      BoltGpuTableCache.uncacheTable("bench_compute")
      df.unpersist()
    }
  }

  test("pg-bolt 14-column Sales OLAP (q1..q7, 10M rows): Spark CPU vs Streaming & Resident Bolt GPU", Benchmark) {
    val n = benchRows
    val salesDf: DataFrame = spark.range(0L, n, 1L, numPartitions = 8)
      .select(
        (col("id") % 100L).cast("int").as("region_id"),
        (col("id") % 50L).cast("int").as("category_id"),
        (col("id") % 1000L).cast("int").as("store_id"),
        (col("id") % 500000L).cast("int").as("customer_id"),
        (col("id") % 1825L).cast("int").as("order_day"),
        ((col("id") % 10L) + 1L).cast("int").as("quantity"),
        (((col("id") % 10000L) + 100L).cast("double") / 100.0).as("price"),
        lit(0.0825).as("tax"),
        ((col("id") % 20L).cast("double") * 0.5).as("discount"),
        (((col("id") % 50L) + 5L).cast("double") * 0.25).as("shipping_cost"),
        (lit(37.0f) + ((col("id") % 200L).cast("float") * 0.01f)).as("store_lat"),
        (lit(-123.0f) + ((col("id") % 200L).cast("float") * 0.01f)).as("store_lon"),
        (((col("id") % 500L) + 100L).cast("double") / 100.0).cast("decimal(10,4)").as("unit_margin")
      )
      .cache()
    salesDf.count() shouldBe n

    val gpuSalesDf = BoltGpuTableCache.cacheDataFrame(spark, salesDf, "bench_pg_sales")
    try {
      def runSalesSuite(title: String, targetDf: DataFrame): Unit = {
        println(s"\n=========================================================================================")
        println(f"  $title ($n%,d ROWS)")
        println(s"=========================================================================================")
        println(f"| ${"Query"}%-34s | ${"Spark CPU"}%11s | ${"Bolt GPU"}%11s | ${"Speedup"}%7s | ${"Bolt Throughput"}%17s |")
        println(s"|------------------------------------|-------------|-------------|---------|-------------------|")

        // q1_article_region_net
        runBench(
          "q1_article_region_net",
          n,
          withBoltEnabled(false) {
            salesDf.filter(col("region_id") < 50)
              .groupBy("region_id")
              .agg(sum((col("price") * (lit(1.0) + col("tax"))) - col("discount")).as("net_total"))
              .orderBy("region_id")
              .collect()
          },
          withBoltEnabled(true) {
            targetDf.filter(col("region_id") < 50)
              .groupBy("region_id")
              .agg(sum((col("price") * (lit(1.0) + col("tax"))) - col("discount")).as("net_total"))
              .orderBy("region_id")
              .collect()
          },
          (c: Array[Row], g: Array[Row]) => {
            g.length shouldBe c.length
            g.zip(c).foreach { case (gr, cr) =>
              gr.getInt(0) shouldBe cr.getInt(0)
              approxEqual(gr.getDouble(1), cr.getDouble(1))
            }
          }
        )

        // q2_region_category_rev
        runBench(
          "q2_region_category_rev",
          n,
          withBoltEnabled(false) {
            salesDf.filter(col("order_day") >= 365 && col("order_day") < 1460)
              .groupBy("region_id", "category_id")
              .agg(
                sum(col("quantity") * col("price") * (lit(1.0) - col("discount") / 100.0)).as("gross_revenue"),
                avg("price").as("avg_price"),
                count(lit(1)).as("order_lines")
              )
              .orderBy("region_id", "category_id")
              .collect()
          },
          withBoltEnabled(true) {
            targetDf.filter(col("order_day") >= 365 && col("order_day") < 1460)
              .groupBy("region_id", "category_id")
              .agg(
                sum(col("quantity") * col("price") * (lit(1.0) - col("discount") / 100.0)).as("gross_revenue"),
                avg("price").as("avg_price"),
                count(lit(1)).as("order_lines")
              )
              .orderBy("region_id", "category_id")
              .collect()
          },
          (c: Array[Row], g: Array[Row]) => {
            g.length shouldBe c.length
            g.head.getInt(0) shouldBe c.head.getInt(0)
            approxEqual(g.head.getDouble(2), c.head.getDouble(2))
          }
        )

        // q3_store_profit
        runBench(
          "q3_store_profit",
          n,
          withBoltEnabled(false) {
            salesDf.filter(col("quantity") >= 2 && col("price") > 20.0)
              .groupBy("store_id")
              .agg(
                sum((col("quantity") * col("price") * (lit(1.0) + col("tax"))) - col("discount") - col("shipping_cost")).as("net_profit"),
                sum("quantity").as("total_units")
              )
              .orderBy("store_id")
              .collect()
          },
          withBoltEnabled(true) {
            targetDf.filter(col("quantity") >= 2 && col("price") > 20.0)
              .groupBy("store_id")
              .agg(
                sum((col("quantity") * col("price") * (lit(1.0) + col("tax"))) - col("discount") - col("shipping_cost")).as("net_profit"),
                sum("quantity").as("total_units")
              )
              .orderBy("store_id")
              .collect()
          },
          (c: Array[Row], g: Array[Row]) => {
            g.length shouldBe c.length
            g.head.getInt(0) shouldBe c.head.getInt(0)
            approxEqual(g.head.getDouble(1), c.head.getDouble(1))
          }
        )

        // q4_scalar_audit
        runBench(
          "q4_scalar_audit",
          n,
          withBoltEnabled(false) {
            salesDf.filter((col("quantity") * col("price")) > 250.0 && col("region_id") < 80)
              .agg(sum(((col("quantity") * col("price") * (lit(1.0) + col("tax"))) - col("discount")) * 0.97 - col("shipping_cost") * 1.05))
              .collect().head.getDouble(0)
          },
          withBoltEnabled(true) {
            targetDf.filter((col("quantity") * col("price")) > 250.0 && col("region_id") < 80)
              .agg(sum(((col("quantity") * col("price") * (lit(1.0) + col("tax"))) - col("discount")) * 0.97 - col("shipping_cost") * 1.05))
              .collect().head.getDouble(0)
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )

        // q5_customer_ltv (500K groups)
        runBench(
          "q5_customer_ltv",
          n,
          withBoltEnabled(false) {
            salesDf.filter(col("order_day") >= 730)
              .groupBy("customer_id")
              .agg(sum(col("quantity") * col("price") - col("discount")).as("lifetime_spend"))
              .count()
          },
          withBoltEnabled(true) {
            targetDf.filter(col("order_day") >= 730)
              .groupBy("customer_id")
              .agg(sum(col("quantity") * col("price") - col("discount")).as("lifetime_spend"))
              .count()
          },
          (c: Long, g: Long) => g shouldBe c
        )

        // q6_geo_distance_agg (Float32 GPS)
        val dLat = col("store_lat") - lit(37.7749f)
        val dLon = col("store_lon") + lit(122.4194f)
        val distSq = dLat * dLat + (dLon * dLon) * lit(0.625f)
        runBench(
          "q6_geo_distance_agg",
          n,
          withBoltEnabled(false) {
            salesDf.filter(distSq < lit(25.0f))
              .groupBy("region_id")
              .agg(count(lit(1)).as("nearby_orders"), sum(distSq).as("dist_sq_sum"))
              .orderBy("region_id")
              .collect()
          },
          withBoltEnabled(true) {
            targetDf.filter(distSq < lit(25.0f))
              .groupBy("region_id")
              .agg(count(lit(1)).as("nearby_orders"), sum(distSq).as("dist_sq_sum"))
              .orderBy("region_id")
              .collect()
          },
          (c: Array[Row], g: Array[Row]) => {
            g.length shouldBe c.length
            g.head.getInt(0) shouldBe c.head.getInt(0)
          }
        )

        // q7_decimal_settlement (Decimal128)
        runBench(
          "q7_decimal_settlement",
          n,
          withBoltEnabled(false) {
            salesDf.filter(col("unit_margin") > lit(1.5000))
              .agg(sum(col("unit_margin") * col("quantity")))
              .collect().head.getDecimal(0).doubleValue()
          },
          withBoltEnabled(true) {
            targetDf.filter(col("unit_margin") > lit(1.5000))
              .agg(sum(col("unit_margin") * col("quantity")))
              .collect().head.getDecimal(0).doubleValue()
          },
          (c: Double, g: Double) => approxEqual(g, c)
        )

        println(s"=========================================================================================\n")
      }

      runSalesSuite("PG-BOLT SALES OLAP STREAMING - SPARK CPU vs CRATON BOLT GPU", salesDf)
      runSalesSuite("PG-BOLT SALES OLAP RESIDENT - SPARK CPU vs RESIDENT BOLT GPU", gpuSalesDf)
    } finally {
      BoltGpuTableCache.uncacheTable("bench_pg_sales")
      salesDf.unpersist()
    }
  }
}
