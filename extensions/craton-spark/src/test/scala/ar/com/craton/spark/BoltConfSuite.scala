// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.apache.spark.SparkConf
import org.apache.spark.sql.internal.SQLConf
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

class BoltConfSuite extends AnyFunSuite with Matchers {

  test("values are trimmed, defaulted and validated the same way for SQLConf and SparkConf") {
    val sql = new SQLConf
    BoltConf.isEnabled(sql) shouldBe true
    BoltConf.targetBatchRows(sql) shouldBe BoltConf.DefaultTargetBatchRows
    sql.setConfString(BoltConf.ENABLED_KEY, " false ")
    sql.setConfString(BoltConf.TARGET_BATCH_ROWS_KEY, " 1000")
    BoltConf.isEnabled(sql) shouldBe false
    BoltConf.targetBatchRows(sql) shouldBe 1000

    val spark = new SparkConf(false).set(BoltConf.ENABLED_KEY, " FALSE").set(BoltConf.VRAM_FRACTION_KEY, "0.5 ")
    BoltConf.isEnabled(spark) shouldBe false
    BoltConf.vramFraction(spark) shouldBe 0.5
  }

  test("invalid values name the key") {
    val sql = new SQLConf
    sql.setConfString(BoltConf.TARGET_BATCH_ROWS_KEY, "lots")
    the[IllegalArgumentException] thrownBy BoltConf.targetBatchRows(sql) should have message
      s"${BoltConf.TARGET_BATCH_ROWS_KEY} must be an integer, got 'lots'"
    sql.setConfString(BoltConf.TARGET_BATCH_ROWS_KEY, "0")
    an[IllegalArgumentException] should be thrownBy BoltConf.targetBatchRows(sql)
    an[IllegalArgumentException] should be thrownBy
      BoltConf.vramFraction(new SparkConf(false).set(BoltConf.VRAM_FRACTION_KEY, "1.5"))
  }

  test("residentScanPartitions, shuffleEnabled and gpuDeviceOrdinal defaults and validation") {
    val sql = new SQLConf
    BoltConf.residentScanPartitions(sql) shouldBe 1
    BoltConf.shuffleEnabled(sql) shouldBe false

    sql.setConfString(BoltConf.RESIDENT_SCAN_PARTITIONS_KEY, " 4 ")
    sql.setConfString(BoltConf.SHUFFLE_ENABLED_KEY, " true ")
    BoltConf.residentScanPartitions(sql) shouldBe 4
    BoltConf.shuffleEnabled(sql) shouldBe true

    val spark = new SparkConf(false)
    BoltConf.residentScanPartitions(spark) shouldBe 1
    BoltConf.shuffleEnabled(spark) shouldBe false
    BoltConf.gpuDeviceOrdinal(spark) shouldBe None

    spark
      .set(BoltConf.RESIDENT_SCAN_PARTITIONS_KEY, " 8 ")
      .set(BoltConf.SHUFFLE_ENABLED_KEY, " TRUE ")
      .set(BoltConf.GPU_DEVICE_ORDINAL_KEY, " 2 ")
    BoltConf.residentScanPartitions(spark) shouldBe 8
    BoltConf.shuffleEnabled(spark) shouldBe true
    BoltConf.gpuDeviceOrdinal(spark) shouldBe Some(2)

    sql.setConfString(BoltConf.RESIDENT_SCAN_PARTITIONS_KEY, "0")
    the[IllegalArgumentException] thrownBy BoltConf.residentScanPartitions(sql) should have message
      s"requirement failed: ${BoltConf.RESIDENT_SCAN_PARTITIONS_KEY} must be >= 1, got 0"

    sql.setConfString(BoltConf.RESIDENT_SCAN_PARTITIONS_KEY, "many")
    the[IllegalArgumentException] thrownBy BoltConf.residentScanPartitions(sql) should have message
      s"${BoltConf.RESIDENT_SCAN_PARTITIONS_KEY} must be an integer, got 'many'"

    an[IllegalArgumentException] should be thrownBy
      BoltConf.gpuDeviceOrdinal(new SparkConf(false).set(BoltConf.GPU_DEVICE_ORDINAL_KEY, "-1"))
    the[IllegalArgumentException] thrownBy
      BoltConf.gpuDeviceOrdinal(new SparkConf(false).set(BoltConf.GPU_DEVICE_ORDINAL_KEY, "gpu0")) should have message
      s"${BoltConf.GPU_DEVICE_ORDINAL_KEY} must be an integer, got 'gpu0'"
    BoltConf.gpuDeviceOrdinal(new SparkConf(false).set(BoltConf.GPU_DEVICE_ORDINAL_KEY, "  ")) shouldBe None
  }
}
