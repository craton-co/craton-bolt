// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import java.util.concurrent.{Callable, Executors, TimeUnit}

import scala.collection.JavaConverters._

import org.apache.spark.sql.functions._

import ar.com.craton.spark.jni.BoltJniBridge

/**
 * Concurrency stress test executing multiple Spark SQL queries in parallel on a
 * `local[4]` executor sharing one CUDA primary context / `StreamPool` / `BoltExecutorRuntime`.
 */
class BoltConcurrencyStressSuite extends SparkTestBase {

  override protected def sparkThreads: Int = 4

  test("Concurrent local[4] tasks across 8 worker threads complete without GPU/stream corruption", RequiresGpu) {
    val s = spark
    import s.implicits._

    val baseDf = (1 to 20000)
      .map(i => (i, i % 50, i.toDouble * 1.1, s"k_${i % 10}"))
      .toDF("id", "grp", "amount", "tag")
      .repartition(8)
      .cache()
    baseDf.count()

    val dimDf = (0 until 50).map(i => (i, i * 3L)).toDF("grp_id", "weight")

    val expectedFilter = withBoltEnabled(false) {
      baseDf
        .filter(col("id") > 5000 && col("grp") < 25)
        .select(col("id"), (col("amount") * 2.0).as("v"))
        .collect()
        .sortBy(_.getInt(0))
    }

    val expectedAgg = withBoltEnabled(false) {
      baseDf
        .groupBy(col("grp"))
        .agg(sum(col("amount")).as("s"), count(col("id")).as("c"))
        .collect()
        .sortBy(_.getInt(0))
    }

    val pool = Executors.newFixedThreadPool(8)
    try {
      withBoltEnabled(true) {
        withSqlConf("spark.sql.adaptive.enabled" -> "false") {
          val tasks: java.util.List[Callable[Unit]] = (0 until 16).map { idx =>
            new Callable[Unit] {
              override def call(): Unit = {
                idx % 3 match {
                  case 0 =>
                    val rows = baseDf
                      .filter(col("id") > 5000 && col("grp") < 25)
                      .select(col("id"), (col("amount") * 2.0).as("v"))
                      .collect()
                      .sortBy(_.getInt(0))
                    rows.length shouldBe expectedFilter.length
                    rows.zip(expectedFilter).foreach { case (a, e) =>
                      a.getInt(0) shouldBe e.getInt(0)
                      a.getDouble(1) shouldBe (e.getDouble(1) +- 1e-6)
                    }

                  case 1 =>
                    val rows = baseDf
                      .groupBy(col("grp"))
                      .agg(sum(col("amount")).as("s"), count(col("id")).as("c"))
                      .collect()
                      .sortBy(_.getInt(0))
                    rows.length shouldBe expectedAgg.length
                    rows.zip(expectedAgg).foreach { case (a, e) =>
                      a.getInt(0) shouldBe e.getInt(0)
                      a.getLong(2) shouldBe e.getLong(2)
                      a.getDouble(1) shouldBe (e.getDouble(1) +- 1e-4)
                    }

                  case 2 =>
                    val joined = baseDf
                      .join(broadcast(dimDf), baseDf("grp") === dimDf("grp_id"), "inner")
                      .select(baseDf("id"), dimDf("weight"))
                      .count()
                    joined shouldBe 20000L
                }
              }
            }
          }.asJava

          val futures = pool.invokeAll(tasks, 120, TimeUnit.SECONDS).asScala
          futures.foreach(_.get())
        }
      }
    } finally {
      pool.shutdownNow()
      baseDf.unpersist()
    }

    val stats = BoltJniBridge.vramStats()
    stats should not be null
    stats(0) should be >= 0L
  }
}
