// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.apache.spark.SparkConf
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

class BoltSparkPluginSuite extends AnyFunSuite with Matchers {

  test("selectGpuDeviceId defaults to 0 when no addresses or override are given") {
    val conf = new SparkConf(false)
    BoltSparkPlugin.selectGpuDeviceId(conf, Seq.empty) shouldBe 0
    BoltSparkPlugin.selectGpuDeviceId(conf, null) shouldBe 0
  }

  test("selectGpuDeviceId picks the numerically smallest valid non-negative address") {
    val conf = new SparkConf(false)
    BoltSparkPlugin.selectGpuDeviceId(conf, Seq("3", "1", "2")) shouldBe 1
    BoltSparkPlugin.selectGpuDeviceId(conf, Seq("10", "2")) shouldBe 2
    BoltSparkPlugin.selectGpuDeviceId(conf, Seq("invalid", "-1", " 2 ", "1")) shouldBe 1
    BoltSparkPlugin.selectGpuDeviceId(conf, Seq("gpu-a", "gpu-b")) shouldBe 0
  }

  test("selectGpuDeviceId honors explicit deviceOrdinal override") {
    val conf = new SparkConf(false).set(BoltConf.GPU_DEVICE_ORDINAL_KEY, "3")
    BoltSparkPlugin.selectGpuDeviceId(conf, Seq("0", "1")) shouldBe 3
    BoltSparkPlugin.selectGpuDeviceId(conf, Seq.empty) shouldBe 3
  }
}
