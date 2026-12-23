// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import java.math.{BigDecimal => JBigDecimal}

import ar.com.craton.spark.exec.{BoltBatchCoalescer, BoltFusedExec, BoltGpuScanExec, BoltGpuTableCache}
import ar.com.craton.spark.rules.BoltPlanEmitter
import org.apache.arrow.memory.RootAllocator
import org.apache.arrow.vector.{Float8Vector, IntVector}
import org.apache.spark.sql.{DataFrame, Row}
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.exchange.ShuffleExchangeExec
import org.apache.spark.sql.execution.vectorized.{OffHeapColumnVector, OnHeapColumnVector}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.{ArrowColumnVector, ColumnarBatch}

/**
 * Differential correctness suite running queries with `spark.craton.bolt.enabled=false`
 * (Spark CPU baseline) vs `true` (Craton Bolt) across operators and edge cases.
 */
class SparkCpuVsBoltSuite extends SparkTestBase {

  /**
   * Runs `buildQuery` on Spark CPU and on Bolt and compares the rows. With
   * `expectBolt` (the default) the Bolt run must actually contain a `BoltFusedExec`,
   * so a silent CPU fallback cannot make the comparison pass trivially.
   */
  private def runDifferential(
      buildQuery: => DataFrame,
      preserveOrder: Boolean = false,
      expectBolt: Boolean = true): Unit = {
    val cpuDf = withBoltEnabled(false) {
      val df = buildQuery
      // Materialize plan and rows under CPU config
      df.collect()
      df
    }
    withBoltEnabled(true) {
      val df = buildQuery
      checkAnswer(df, cpuDf, preserveOrder = preserveOrder)
      if (expectBolt) {
        withClue(s"Expected a BoltFusedExec in:\n${executedPlan(df)}\n") {
          hasBoltFusedExec(df) shouldBe true
        }
      }
    }
  }

  test("Filter + Project chains match CPU baseline", RequiresGpu) {
    val s = spark
    import s.implicits._

    val df = (1 to 10000)
      .map(i => (i, (i % 7).toLong, i * 1.25, i % 2 == 0, s"row_$i"))
      .toDF("id", "grp", "amount", "flag", "label")

    runDifferential {
      df.filter(col("id") > 250 && col("flag") === true && col("amount") < 9000.0)
        .select(
          col("id"),
          (col("amount") * 1.21 + 10.0).as("taxed"),
          (col("grp") + 1L).as("grp_next"),
          col("label"))
    }
  }

  test("HashAggregate SUM, COUNT, MIN, MAX, AVG, STDDEV (low and high cardinality)", RequiresGpu) {
    val s = spark
    import s.implicits._

    // Low cardinality single-key & multi-key
    val lowCard = (1 to 5000)
      .map(i => (i % 13, s"cat_${i % 5}", i.toDouble * 0.5, i.toLong))
      .toDF("k1", "k2", "v_dbl", "v_lng")

    runDifferential {
      lowCard
        .groupBy(col("k1"))
        .agg(
          sum(col("v_dbl")).as("s_dbl"),
          count(col("v_lng")).as("cnt"),
          min(col("v_lng")).as("mn"),
          max(col("v_lng")).as("mx"),
          avg(col("v_dbl")).as("av"))
    }

    runDifferential {
      lowCard
        .groupBy(col("k1"), col("k2"))
        .agg(sum(col("v_lng")).as("sum_l"), count(lit(1)).as("cnt"))
    }

    // Complete-mode STDDEV on single partition as well as multi-partition STDDEV
    runDifferential {
      lowCard
        .coalesce(1)
        .groupBy(col("k1"))
        .agg(
          stddev_samp(col("v_dbl")).as("sd_samp"),
          stddev_pop(col("v_dbl")).as("sd_pop"),
          avg(col("v_dbl")).as("av"))
    }

    // High cardinality (> 25K groups)
    val highCard = (1 to 60000)
      .map(i => (i % 30000, i.toDouble))
      .toDF("hk", "hv")

    runDifferential {
      highCard
        .groupBy(col("hk"))
        .agg(sum(col("hv")).as("s"), count(col("hv")).as("c"))
    }
  }

  test("SortExec ASC and DESC match CPU baseline", RequiresGpu) {
    val s = spark
    import s.implicits._

    val df = (1 to 5000)
      .map(i => ((i * 37) % 1000, (i * 13).toDouble, s"s_${i % 17}"))
      .toDF("k", "score", "tag")

    runDifferential(
      df.filter(col("k") < 500).orderBy(col("k").asc, col("score").desc),
      preserveOrder = true)

    runDifferential(
      df.select(col("k"), col("score")).orderBy(col("score").desc, col("k").asc),
      preserveOrder = true)
  }

  test("BroadcastHashJoin INNER and LEFT OUTER match CPU baseline with AQE off and on", RequiresGpu) {
    val s = spark
    import s.implicits._

    val fact = (1 to 4000).map(i => (i % 200, i, i * 2.5)).toDF("dim_id", "fact_id", "val")
    val dim = (0 until 150).map(i => (i, s"dim_$i", i * 10L)).toDF("id", "name", "weight")

    Seq("false", "true").foreach { aqeEnabled =>
      withSqlConf("spark.sql.adaptive.enabled" -> aqeEnabled) {
        runDifferential {
          fact
            .join(broadcast(dim), fact("dim_id") === dim("id"), "inner")
            .select(fact("fact_id"), dim("name"), (fact("val") + dim("weight")).as("total"))
        }

        runDifferential {
          fact
            .join(broadcast(dim), fact("dim_id") === dim("id"), "left_outer")
            .select(fact("fact_id"), fact("dim_id"), dim("name"), fact("val"))
        }
      }
    }
  }

  test("Edge cases: NULLs in every column, NaN/-0.0, Decimal128, empty 0-row, single-row partitions", RequiresGpu) {
    val schema = StructType(Seq(
      StructField("id", IntegerType, nullable = true),
      StructField("lval", LongType, nullable = true),
      StructField("dval", DoubleType, nullable = true),
      StructField("dec", DecimalType(18, 4), nullable = true),
      StructField("txt", StringType, nullable = true)
    ))

    val edgeRows = Seq(
      Row(1, 100L, -0.0d, new JBigDecimal("123.4500"), "alpha"),
      Row(2, 200L, 0.0d, new JBigDecimal("-999999999999.9999"), "beta"),
      Row(3, null, Double.NaN, new JBigDecimal("0.0001"), null),
      Row(null, 300L, Double.PositiveInfinity, null, "gamma"),
      Row(null, null, null, null, null),
      Row(4, -50L, -42.5d, new JBigDecimal("42.0000"), "")
    )
    val edgeDf = spark.createDataFrame(
      spark.sparkContext.parallelize(edgeRows, 3),
      schema)

    runDifferential {
      edgeDf
        .filter(col("id") > 0 || col("id").isNull)
        .select(col("id"), col("lval"), col("dval"), col("dec"), col("txt"))
    }

    // isnan() has no Bolt lowering, so this stage must fall back and still match.
    runDifferential(
      edgeDf
        .filter(col("dval").isNull || col("dval") > -100.0 || isnan(col("dval")))
        .select(col("id"), col("lval"), col("dval"), col("dec"), col("txt")),
      expectBolt = false)

    runDifferential {
      edgeDf
        .groupBy(col("id"))
        .agg(
          count(col("lval")).as("cnt_l"),
          count(lit(1)).as("cnt_all"),
          sum(col("dec")).as("sum_dec"),
          min(col("lval")).as("min_l"),
          max(col("lval")).as("max_l"))
    }

    // Empty 0-row DataFrame
    val emptyDf = spark.createDataFrame(spark.sparkContext.emptyRDD[Row], schema)
    runDifferential {
      emptyDf.filter(col("id") > 0).select(col("id"), col("dec"))
    }
    runDifferential {
      emptyDf.agg(count(col("id")).as("cnt"), sum(col("lval")).as("sm"))
    }

    // Single-row partition
    val singleRowDf = spark.createDataFrame(
      spark.sparkContext.parallelize(Seq(Row(7, 70L, 7.5d, new JBigDecimal("7.7500"), "solo")), 1),
      schema)
    runDifferential {
      singleRowDf.filter(col("id") === 7).select(col("id"), (col("dval") * 2.0).as("d2"))
    }
  }

  test("BoltBatchCoalescer decodes dictionary-encoded vectors (Parquet lazy dictionary decoding)") {
    // Spark's vectorized Parquet reader keeps low-cardinality numeric pages as dictionary ids
    // and leaves the value buffer unfilled; the coalescer must decode through the dictionary.
    val dict = new org.apache.spark.sql.execution.vectorized.Dictionary {
      override def decodeToInt(id: Int): Int = id * 10
      override def decodeToLong(id: Int): Long = id * 100L
      override def decodeToFloat(id: Int): Float = id + 0.25f
      override def decodeToDouble(id: Int): Double = id + 0.5
      override def decodeToBinary(id: Int): Array[Byte] = throw new UnsupportedOperationException
    }
    val types = Seq(IntegerType, LongType, FloatType, DoubleType)
    val attrs = types.zipWithIndex.map { case (dt, i) => AttributeReference(s"c$i", dt, nullable = true)() }
    val allocator = new RootAllocator(64L * 1024L * 1024L)
    try {
      Seq(false, true).foreach { offHeap =>
        val cols = types.map { dt =>
          val v = if (offHeap) new OffHeapColumnVector(6, dt) else new OnHeapColumnVector(6, dt)
          v.reserveDictionaryIds(6)
          (0 until 6).foreach(i => v.getDictionaryIds.putInt(i, i % 3))
          v.setDictionary(dict)
          v
        }
        val batch = new ColumnarBatch(cols.toArray, 6)
        val coalescer = new BoltBatchCoalescer(attrs, "UTC", allocator, targetBatchRows = 16)
        try {
          coalescer.append(batch)
          val root = coalescer.flush().get
          (0 until 6).foreach { i =>
            withClue(s"offHeap=$offHeap row=$i: ") {
              root.getVector(0).getObject(i) shouldBe (i % 3) * 10
              root.getVector(1).getObject(i) shouldBe (i % 3) * 100L
              root.getVector(2).getObject(i) shouldBe (i % 3) + 0.25f
              root.getVector(3).getObject(i) shouldBe (i % 3) + 0.5
            }
          }
        } finally {
          coalescer.close()
          batch.close()
        }
      }
    } finally {
      allocator.close()
    }
  }

  test("AVG partial buffer starts at 0 so a CPU Final merge of all-null groups stays correct", RequiresGpu) {
    val schema = StructType(Seq(StructField("k", IntegerType), StructField("v", DoubleType)))
    // Partition 0 holds only NULLs for key 1, partition 1 holds a value for it.
    val rows = Seq(Row(1, null), Row(1, null), Row(1, 10.0), Row(2, 4.0))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema)
    // round() keeps the Final aggregate on CPU while Bolt runs the Partial step.
    runDifferential {
      df.groupBy(col("k")).agg(round(avg(col("v")), 2).as("a"))
    }
    // Two rows over three partitions leave one partition empty; its scalar buffer must not poison the merge.
    val sparse = spark.createDataFrame(spark.sparkContext.parallelize(Seq(Row(1, 10.0), Row(2, 20.0)), 3), schema)
    runDifferential(sparse.agg(round(avg(col("v")), 2).as("a")), expectBolt = false)
  }

  test("Decimal AVG is rejected for Bolt and keeps Spark's exact result") {
    val schema = StructType(Seq(StructField("k", IntegerType), StructField("v", DecimalType(20, 2))))
    val rows = Seq(
      Row(1, new JBigDecimal("12345678901234567.89")),
      Row(1, new JBigDecimal("12345678901234567.87")))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), schema)
    val query = df.groupBy(col("k")).agg(avg(col("v")).as("a"))
    val aggs = withSqlConf("spark.sql.adaptive.enabled" -> "false") {
      df.groupBy(col("k")).agg(avg(col("v")).as("a")).queryExecution.executedPlan.collect { case a: HashAggregateExec => a }
    }
    aggs should not be empty
    aggs.foreach { agg =>
      BoltPlanEmitter.emit(BoltPlanEmitter.AggregateStage(Nil, agg, agg.child.output)).isLeft shouldBe true
    }
    runDifferential(query, expectBolt = false)
    withBoltEnabled(true) {
      query.collect().head.getDecimal(1) shouldBe new JBigDecimal("12345678901234567.880000")
    }
  }

  test("Aggregate over a single-partition GROUP BY sees the whole partition, not one batch", RequiresGpu) {
    // 30000 rows arrive as several 10000-row batches (spark.sql.inMemoryColumnarStorage.batchSize).
    val df = spark.range(0L, 30000L, 1L, 4).select((col("id") % 100).as("k"), col("id").as("v"))
    withSqlConf(BoltConf.TARGET_BATCH_ROWS_KEY -> "1000") {
      runDifferential {
        df.coalesce(1).groupBy(col("k")).agg(sum(col("v")).as("s"))
          .agg(count(lit(1)).as("groups"), sum(col("s")).as("total"))
      }
    }
  }

  test("COUNT(DISTINCT) plans never offload the PartialMerge stage") {
    val df = spark.range(0L, 2000L, 1L, 4)
      .select((col("id") % 7).as("k"), (col("id") % 13).as("a"), col("id").as("b"))
    val query = df.groupBy(col("k")).agg(countDistinct(col("a")).as("da"), sum(col("b")).as("sb"))
    runDifferential(query, expectBolt = false)
    withBoltEnabled(true) {
      val fusedModes = withSqlConf("spark.sql.adaptive.enabled" -> "false") {
        df.groupBy(col("k")).agg(countDistinct(col("a")).as("da"), sum(col("b")).as("sb"))
          .queryExecution.executedPlan.collect {
            case BoltFusedExec(_, _, BoltPlanEmitter.AggregateStage(_, agg, _), _, _, _, _, _, _, _) =>
              agg.aggregateExpressions.map(_.mode)
          }.flatten
      }
      fusedModes should not contain (org.apache.spark.sql.catalyst.expressions.aggregate.PartialMerge)
    }
  }

  test("LIKE, startsWith, endsWith and contains treat \\ % _ ' literally", RequiresGpu) {
    val s = spark
    import s.implicits._
    val df = Seq("a%b", "a_b", "axb", "c:\\new", "it's", "%lead", "trail_", "plain").toDF("t")
    runDifferential(df.filter(col("t").startsWith("a%")).select(col("t")))
    runDifferential(df.filter(col("t").endsWith("_")).select(col("t")))
    runDifferential(df.filter(col("t").contains("\\n")).select(col("t")))
    runDifferential(df.filter(col("t").contains("'")).select(col("t")))
    runDifferential(df.filter(col("t").like("a\\_b")).select(col("t")))
    runDifferential(df.filter(col("t") === "c:\\new").select(col("t")))
  }

  test("NaN compares and aggregates with Spark semantics (NaN is the largest value)", RequiresGpu) {
    val schema = StructType(Seq(StructField("k", IntegerType), StructField("d", DoubleType)))
    val rows = Seq(Row(1, Double.NaN, 1.0), Row(1, 1.0, Double.NaN), Row(2, -3.0, -3.0), Row(2, Double.NaN, Double.NaN),
      Row(3, 2.0, 1.0), Row(4, null, Double.NaN), Row(5, Double.NaN, null))
    val schema3 = StructType(schema.fields :+ StructField("e", DoubleType))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), schema3)
    runDifferential(df.filter(col("d") > 0.0).select(col("k"), col("d")))
    runDifferential(df.filter(col("d") <= 1.0).select(col("k"), col("d")))
    Seq[(org.apache.spark.sql.Column, org.apache.spark.sql.Column) => org.apache.spark.sql.Column](
      _ === _, _ < _, _ <= _, _ > _, _ >= _).foreach { cmp =>
      runDifferential(df.select(col("k"), cmp(col("d"), col("e")).as("c")))
    }
    runDifferential(df.groupBy(col("k")).agg(max(col("d")).as("mx"), min(col("d")).as("mn")))
    runDifferential(df.orderBy(col("d").asc, col("k").asc).select(col("k"), col("d")), preserveOrder = true)
    runDifferential(df.orderBy(col("d").desc, col("k").asc).select(col("k"), col("d")), preserveOrder = true)
  }

  test("ANSI integer overflow and Decimal(38) SUM overflow keep Spark's error/NULL semantics") {
    val ints = spark.range(0L, 100L, 1L, 2).select((col("id") + 2147483500L).cast("int").as("i"))
    withSqlConf("spark.sql.ansi.enabled" -> "true") {
      // Bolt wraps integer overflow, so ANSI arithmetic and narrowing casts stay on Spark CPU.
      runDifferential(ints.select((col("i") - 1).as("m")), expectBolt = false)
      runDifferential(ints.select(col("i").cast("long").cast("int").as("c")), expectBolt = false)
      withBoltEnabled(true) {
        intercept[Exception](ints.select((col("i") * 2).as("m")).collect())
      }
    }
    val big = new JBigDecimal("9" * 38)
    val schema = StructType(Seq(StructField("k", IntegerType), StructField("v", DecimalType(38, 0))))
    val decs = spark.createDataFrame(spark.sparkContext.parallelize(Seq(Row(1, big), Row(1, big), Row(2, big)), 2), schema)
    runDifferential(decs.groupBy(col("k")).agg(sum(col("v")).as("s")), expectBolt = false)
  }

  test("Identical fused subtrees share one exchange (ReusedExchange) like on Spark CPU", RequiresGpu) {
    val df = spark.range(0L, 5000L, 1L, 4).select((col("id") % 20).as("k"), col("id").as("v"))
    def agg = df.filter(col("v") > 10L).groupBy(col("k")).agg(sum(col("v")).as("s"))
    withSqlConf("spark.sql.adaptive.enabled" -> "false") {
      runDifferential(agg.as("a").join(agg.as("b"), "k"))
      withBoltEnabled(true) {
        val plan = agg.as("a").join(agg.as("b"), "k").queryExecution.executedPlan
        plan.collect { case r: org.apache.spark.sql.execution.exchange.ReusedExchangeExec => r } should not be empty
      }
    }
  }

  test("With AQE the broadcast build side is computed once, not re-broadcast for Bolt", RequiresGpu) {
    val s = spark
    import s.implicits._
    val builds = spark.sparkContext.longAccumulator("buildRows")
    // A typed map stays on Spark CPU and counts every time the build side is computed.
    val dim = (0 until 50).toDS().map { i => builds.add(1); (i, i * 10L) }.toDF("id", "w")
    val fact = spark.range(0L, 4000L, 1L, 4).select((col("id") % 50).cast("int").as("dim_id"), col("id").as("v"))
    withSqlConf("spark.sql.adaptive.enabled" -> "true") {
      runDifferential(fact.join(broadcast(dim), fact("dim_id") === dim("id")).select(fact("v"), dim("w")))
      builds.reset()
      withBoltEnabled(true) {
        fact.join(broadcast(dim), fact("dim_id") === dim("id")).select(fact("v"), dim("w")).collect()
      }
      builds.value shouldBe 50L
    }
  }

  test("A broadcast table is uploaded once per executor, not once per task", RequiresGpu) {
    val s = spark
    import s.implicits._
    val dim = (0 until 50).map(i => (i, i * 10L)).toDF("id", "w")
    // Eight probe partitions on local[2]: tasks run one after another and each holds the broadcast briefly.
    val fact = spark.range(0L, 8000L, 1L, 8).select((col("id") % 50).cast("int").as("dim_id"), col("id").as("v"))
    withSqlConf("spark.sql.adaptive.enabled" -> "false") {
      withBoltEnabled(true) {
        val q = fact.join(broadcast(dim), fact("dim_id") === dim("id")).select(fact("v"), dim("w"))
        q.collect().length shouldBe 8000
        val uploads = q.queryExecution.executedPlan.collect { case f: BoltFusedExec => f.metrics("broadcastUploads").value }
        uploads should not be empty
        uploads.sum shouldBe 1L
      }
    }
  }

  test("Full-partition Sort and aggregate over many input batches with strings match CPU", RequiresGpu) {
    // 400k rows per partition arrive as 40 RowToColumnar batches and are buffered as one partition.
    val df = spark.range(0L, 800000L, 1L, 2)
      .select((col("id") % 997).as("k"), col("id").as("v"), concat(lit("s_"), (col("id") % 31).cast("string")).as("t"))
    withSqlConf(BoltConf.TARGET_BATCH_ROWS_KEY -> "50000") {
      runDifferential(df.filter(col("v") % 3 === 0).orderBy(col("k").desc, col("v").asc), preserveOrder = true)
      runDifferential(df.coalesce(1).groupBy(col("k")).agg(sum(col("v")).as("s"), count(col("t")).as("c")))
    }
  }

  test("BoltBatchCoalescer appends mixed fixed-width and writer columns (incl. NULLs) across batches") {
    val types = Seq(IntegerType, LongType, DoubleType, DateType, TimestampType, StringType, BooleanType, DecimalType(12, 2))
    val attrs = types.zipWithIndex.map { case (dt, i) => AttributeReference(s"c$i", dt, nullable = true)() }
    def batch(base: Int, rows: Int): ColumnarBatch = {
      val cols = types.map(dt => new OnHeapColumnVector(rows, dt))
      (0 until rows).foreach { r =>
        val v = base + r
        if (v % 5 == 0) cols.foreach(_.putNull(r))
        else {
          cols(0).putInt(r, v); cols(1).putLong(r, v * 10L); cols(2).putDouble(r, v + 0.5)
          cols(3).putInt(r, 18000 + v); cols(4).putLong(r, v * 1000000L)
          cols(5).putByteArray(r, s"s$v".getBytes("UTF-8")); cols(6).putBoolean(r, v % 2 == 0)
          cols(7).putDecimal(r, org.apache.spark.sql.types.Decimal(v * 100L + 25L, 12, 2), 12)
        }
      }
      new ColumnarBatch(cols.toArray, rows)
    }
    val allocator = new RootAllocator(64L * 1024L * 1024L)
    val coalescer = new BoltBatchCoalescer(attrs, "UTC", allocator, targetBatchRows = 1000)
    try {
      Seq(batch(1, 7), batch(8, 9)).foreach { b => try coalescer.append(b) shouldBe None finally b.close() }
      val root = coalescer.flush().get
      root.getRowCount shouldBe 16
      (0 until 16).foreach { r =>
        val v = 1 + r
        withClue(s"row $r: ") {
          if (v % 5 == 0) (0 until types.size).foreach(c => root.getVector(c).isNull(r) shouldBe true)
          else {
            root.getVector(0).getObject(r) shouldBe v
            root.getVector(1).getObject(r) shouldBe v * 10L
            root.getVector(2).getObject(r) shouldBe v + 0.5
            root.getVector(3).getObject(r) shouldBe 18000 + v
            root.getVector(4).asInstanceOf[org.apache.arrow.vector.TimeStampMicroTZVector].get(r) shouldBe v * 1000000L
            root.getVector(5).getObject(r).toString shouldBe s"s$v"
            root.getVector(6).getObject(r) shouldBe (v % 2 == 0)
            root.getVector(7).getObject(r) shouldBe new JBigDecimal(s"$v.25")
          }
        }
      }
    } finally {
      coalescer.close()
      allocator.close()
    }
  }

  test("BoltGpuTableCache resident GPU table avoids ShuffleExchange and matches Spark CPU", RequiresGpu) {
    val s = spark
    import s.implicits._

    val rawDf = (0 until 20000)
      .map(i => (i % 50, i % 200, (i % 10).toDouble + 1.0, (i % 7).toDouble * 0.5))
      .toDF("k1", "k2", "v1", "v2")
      .repartition(4)
      .cache()
    rawDf.count() shouldBe 20000L

    val tableName = "test_resident_tbl"
    try {
      withBoltEnabled(true) {
        val gpuDf = BoltGpuTableCache.cacheDataFrame(spark, rawDf, tableName)

        def unwrapAqe(p: SparkPlan): SparkPlan = p match {
          case a: AdaptiveSparkPlanExec => a.executedPlan
          case other => other
        }

        // 1. Single-stage Complete HashAggregate without ShuffleExchange
        val aggQuery = gpuDf.groupBy(col("k1")).agg(sum(col("v1")).as("s1"), avg(col("v2")).as("a2"))
        val cpuAgg = withBoltEnabled(false) {
          rawDf.groupBy(col("k1")).agg(sum(col("v1")).as("s1"), avg(col("v2")).as("a2"))
        }
        checkAnswer(aggQuery, cpuAgg)
        val aggPlan = unwrapAqe(aggQuery.queryExecution.executedPlan)
        aggPlan.collect { case e: ShuffleExchangeExec => e } shouldBe empty
        aggPlan.collect { case e: BoltGpuScanExec => e } should not be empty
        aggPlan.collect { case e: BoltFusedExec => e } should not be empty

        // 2. Multi-key GROUP BY without ShuffleExchange
        val multiAgg = gpuDf.groupBy(col("k1"), col("k2")).agg(sum(col("v1")).as("s1"))
        val cpuMultiAgg = withBoltEnabled(false) {
          rawDf.groupBy(col("k1"), col("k2")).agg(sum(col("v1")).as("s1"))
        }
        checkAnswer(multiAgg, cpuMultiAgg)
        unwrapAqe(multiAgg.queryExecution.executedPlan).collect { case e: ShuffleExchangeExec => e } shouldBe empty

        // 3. Filter + Project + Sort
        val sortQuery = gpuDf
          .filter(col("k1") < 10)
          .select(col("k1"), (col("v1") * col("v2")).as("prod"))
          .orderBy(col("k1").asc, col("prod").desc)
        val cpuSort = withBoltEnabled(false) {
          rawDf
            .filter(col("k1") < 10)
            .select(col("k1"), (col("v1") * col("v2")).as("prod"))
            .orderBy(col("k1").asc, col("prod").desc)
        }
        checkAnswer(sortQuery, cpuSort, preserveOrder = true)
      }
    } finally {
      BoltGpuTableCache.uncacheTable(tableName)
      rawDf.unpersist()
    }
  }

  test("BoltBatchCoalescer handles OnHeapColumnVector, OffHeapColumnVector (with/without nulls), and ArrowColumnVector") {
    val schema = StructType(Seq(
      StructField("id", IntegerType, nullable = true),
      StructField("val_d", DoubleType, nullable = true)
    ))
    val attrs = schema.map(f => AttributeReference(f.name, f.dataType, f.nullable, f.metadata)())
    val allocator = new RootAllocator(64L * 1024L * 1024L)
    try {
      // 1. OnHeapColumnVector without nulls + with nulls
      val onHeapCoalescer = new BoltBatchCoalescer(attrs, "UTC", allocator, targetBatchRows = 16, maxBatchBytes = 64L * 1024L * 1024L, coalesceFullPartition = false)
      try {
        val c0 = new OnHeapColumnVector(4, IntegerType)
        val c1 = new OnHeapColumnVector(4, DoubleType)
        for (i <- 0 until 4) {
          c0.putInt(i, i + 10)
          c1.putDouble(i, i * 1.5)
        }
        val b1 = new ColumnarBatch(Array(c0, c1), 4)
        onHeapCoalescer.append(b1)

        val c0n = new OnHeapColumnVector(3, IntegerType)
        val c1n = new OnHeapColumnVector(3, DoubleType)
        c0n.putInt(0, 100); c1n.putDouble(0, 2.5)
        c0n.putNull(1); c1n.putDouble(1, 3.5)
        c0n.putInt(2, 300); c1n.putNull(2)
        val b2 = new ColumnarBatch(Array(c0n, c1n), 3)
        onHeapCoalescer.append(b2)

        val out = onHeapCoalescer.flush().toArray
        out.map(_.getRowCount).sum shouldBe 7
        val first = out.head
        first.getVector(0).asInstanceOf[IntVector].get(0) shouldBe 10
        first.getVector(0).isNull(5) shouldBe true
        first.getVector(1).isNull(6) shouldBe true
        first.getVector(0).asInstanceOf[IntVector].get(6) shouldBe 300
        out.foreach(_.close())
        b1.close(); b2.close()
      } finally {
        onHeapCoalescer.close()
      }

      // 2. OffHeapColumnVector without nulls + with nulls
      val offHeapCoalescer = new BoltBatchCoalescer(attrs, "UTC", allocator, targetBatchRows = 16, maxBatchBytes = 64L * 1024L * 1024L, coalesceFullPartition = false)
      try {
        val c0 = new OffHeapColumnVector(3, IntegerType)
        val c1 = new OffHeapColumnVector(3, DoubleType)
        for (i <- 0 until 3) {
          c0.putInt(i, i + 1)
          c1.putDouble(i, i + 0.25)
        }
        val b1 = new ColumnarBatch(Array(c0, c1), 3)
        offHeapCoalescer.append(b1)

        val c0n = new OffHeapColumnVector(2, IntegerType)
        val c1n = new OffHeapColumnVector(2, DoubleType)
        c0n.putNull(0); c1n.putDouble(0, 9.5)
        c0n.putInt(1, 42); c1n.putNull(1)
        val b2 = new ColumnarBatch(Array(c0n, c1n), 2)
        offHeapCoalescer.append(b2)

        val out = offHeapCoalescer.flush().toArray
        out.map(_.getRowCount).sum shouldBe 5
        val first = out.head
        first.getVector(0).asInstanceOf[IntVector].get(0) shouldBe 1
        first.getVector(0).isNull(3) shouldBe true
        first.getVector(1).asInstanceOf[Float8Vector].get(3) shouldBe 9.5
        first.getVector(1).isNull(4) shouldBe true
        out.foreach(_.close())
        b1.close(); b2.close()
      } finally {
        offHeapCoalescer.close()
      }

      // 3. ArrowColumnVector zero-copy adoption
      val singleColAttrs = Seq(AttributeReference("id", IntegerType, nullable = true)())
      val arrowCoalescer = new BoltBatchCoalescer(singleColAttrs, "UTC", allocator, targetBatchRows = 16, maxBatchBytes = 64L * 1024L * 1024L, coalesceFullPartition = false)
      val vec = new IntVector("id", allocator)
      try {
        vec.allocateNew(4)
        for (i <- 0 until 4) vec.set(i, i * 10)
        vec.setValueCount(4)
        val av = new ArrowColumnVector(vec)
        val batch = new ColumnarBatch(Array(av), 4)
        arrowCoalescer.append(batch)
        val out = arrowCoalescer.flush().toArray
        out.length shouldBe 1
        out.head.getRowCount shouldBe 4
        out.head.getVector(0).asInstanceOf[IntVector].get(3) shouldBe 30
        out.foreach(_.close())
        batch.close()
      } finally {
        vec.close()
        arrowCoalescer.close()
      }
    } finally {
      allocator.close()
    }
  }
}
