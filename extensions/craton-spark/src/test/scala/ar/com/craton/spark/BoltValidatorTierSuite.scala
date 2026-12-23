// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.functions.{col, lit, rand, udf}
import org.apache.spark.sql.types._

import ar.com.craton.spark.jni.BoltJniBridge
import ar.com.craton.spark.rules.{BoltPlanEmitter, BoltSchema, BoltValidator}

/**
 * Verifies Bolt type support, `BoltJniBridge.checkExecutionTier` `Gpu`/`Hybrid` vs
 * `Host` gatekeeping, and `BoltFusedExec` placement in Spark physical plans.
 */
class BoltValidatorTierSuite extends SparkTestBase {

  test("BoltSchema accepts flat types and rejects nested ArrayType/MapType") {
    BoltSchema.unsupportedTypeReason(IntegerType) shouldBe None
    BoltSchema.unsupportedTypeReason(DecimalType(18, 4)) shouldBe None
    BoltSchema.unsupportedTypeReason(ArrayType(IntegerType)) should not be empty
    BoltSchema.unsupportedTypeReason(MapType(StringType, LongType)) should not be empty
  }

  test("Eligible Filter+Project query is approved for GPU/Hybrid and produces BoltFusedExec", RequiresGpu) {
    val s = spark
    import s.implicits._

    val df = (1 to 1000).map(i => (i, i.toDouble * 1.5)).toDF("id", "amount")
    val cpuQuery = withBoltEnabled(false) {
      val q = df.filter(col("id") > 100).select(col("id"), (col("amount") * 2.0).as("doubled"))
      // Force physical planning under CPU mode before re-enabling Bolt.
      q.queryExecution.executedPlan
      q
    }

    withBoltEnabled(true) {
      val boltQuery =
        df.filter(col("id") > 100).select(col("id"), (col("amount") * 2.0).as("doubled"))
      hasBoltFusedExec(boltQuery) shouldBe true
      hasBoltFusedExec(cpuQuery) shouldBe false
      checkAnswer(boltQuery, cpuQuery)
    }
  }

  test("Unsupported ArrayType, MapType, rand(), and ScalaUDF veto BoltFusedExec and fall back to Spark CPU") {
    val s = spark
    import s.implicits._

    val nestedDf = Seq(
      (1, Seq(10, 20), Map("a" -> 1L)),
      (2, Seq(30), Map("b" -> 2L))
    ).toDF("id", "arr", "mp")

    val baseDf = (1 to 50).map(i => (i, i.toDouble)).toDF("id", "v")
    val plusOneUdf = udf((x: Int) => x + 1)

    withBoltEnabled(true) {
      val qNested = nestedDf.filter(col("id") > 0).select(col("id"), col("arr"), col("mp"))
      hasBoltFusedExec(qNested) shouldBe false
      qNested.collect().length shouldBe 2

      val qRand = baseDf.filter(col("id").cast("double") > (lit(10.5) + rand(7L) * lit(0.1))).select(col("id"), rand(7L).as("r"))
      hasBoltFusedExec(qRand) shouldBe false
      qRand.collect().length shouldBe 40

      val qUdf = baseDf.filter(plusOneUdf(col("id")) > 11).select(plusOneUdf(col("id")).as("inc"))
      hasBoltFusedExec(qUdf) shouldBe false
      qUdf.collect().length shouldBe 40
    }
  }

  test("BoltJniBridge.checkExecutionTier distinguishes Gpu/Hybrid from Host/rejected plans") {
    BoltJniBridge.ensureLoaded()
    val idAttr = AttributeReference("id", IntegerType, nullable = false)()
    val vAttr = AttributeReference("v", DoubleType, nullable = false)()
    val attrs = Seq(idAttr, vAttr)
    val colNames = BoltSchema.colNames(attrs)
    val idCol = colNames(idAttr.exprId)
    val vCol = colNames(vAttr.exprId)

    val gpuDecision = BoltValidator.checkExecutionTier(
      attrs,
      s"SELECT $idCol, $vCol * 2.0 AS doubled FROM ${BoltPlanEmitter.DefaultInputTableName} WHERE $idCol > 10",
      allowHybrid = true)
    gpuDecision.isRight shouldBe true
    Set("GPU", "HYBRID") should contain(gpuDecision.toOption.get.tier.toUpperCase(java.util.Locale.ROOT))
    gpuDecision.toOption.get.outputTypes shouldBe Seq("Int32", "Float64")

    // Unresolvable / Host-vetoed query must not pass gatekeeper
    val hostOrRejected = BoltValidator.checkExecutionTier(
      attrs,
      s"SELECT $idCol FROM __nonexistent_table",
      allowHybrid = false)
    hostOrRejected.isLeft shouldBe true
  }
}
