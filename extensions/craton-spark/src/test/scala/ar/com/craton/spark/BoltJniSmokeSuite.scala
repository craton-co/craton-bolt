// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import java.nio.file.Files

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions.col
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import ar.com.craton.spark.exec.BoltFusedExec
import ar.com.craton.spark.jni.{BoltJniBridge, BoltNativeException, NativeLoader}

/**
 * Smoke tests verifying native library loading, JNI readiness banner,
 * executor lifecycle init/shutdown, VRAM stats telemetry, and panic/error containment.
 */
class BoltJniSmokeSuite extends AnyFunSuite with Matchers {

  test("NativeLoader loads library and ping returns craton-bolt-0.16.0-ready") {
    BoltJniBridge.ensureLoaded()
    NativeLoader.isLoaded shouldBe true
    BoltJniBridge.ping() shouldBe "craton-bolt-0.16.0-ready"
  }

  test("BoltSparkPlugin exposes non-null DriverPlugin and ExecutorPlugin") {
    val plugin = new BoltSparkPlugin()
    plugin.driverPlugin() should not be null
    plugin.executorPlugin() should not be null
  }

  test("Executor lifecycle initExecutor, vramStats, and shutdownExecutor succeed cleanly") {
    val tempCache = Files.createTempDirectory("bolt-smoke-ptx-")
    try {
      BoltJniBridge.initExecutor(0, 0L, 0.65, tempCache.toAbsolutePath.toString, true, true)
      val stats = BoltJniBridge.vramStats()
      stats should not be null
      stats.length should be >= 2
      stats(0) should be >= 0L // reserved/used bytes
      stats(1) should be >= 0L // configured limit bytes (0 in cuda-stub)
    } finally {
      BoltJniBridge.shutdownExecutor()
      BoltSparkPlugin.shutdownExecutor()
    }
    // Idempotent second shutdown must not crash or throw
    BoltJniBridge.shutdownExecutor()
  }

  test("JNI error boundary converts invalid handle release into BoltNativeException") {
    BoltJniBridge.ensureLoaded()
    val ex = intercept[BoltNativeException] {
      BoltJniBridge.releaseDeviceColumnHandle(-1L)
    }
    ex.getMessage should not be empty
  }

  private def verifyBoltSessionQuery(session: SparkSession): Unit = {
    val df = session
      .range(0L, 100L, 1L, 2)
      .filter(col("id") >= 10L)
      .select(col("id"), (col("id") * 2L).as("doubled"))
    val fused = df.queryExecution.executedPlan.collect { case e: BoltFusedExec => e }
    fused should not be empty
    df.count() shouldBe 90L
  }

  test("BoltSessionExtensions works directly via spark.sql.extensions", RequiresGpu) {
    val warehouseDir = Files.createTempDirectory("bolt-ext-warehouse-")
    BoltSparkPlugin.ensureExecutorInitialized()
    var session: SparkSession = null
    try {
      session = SparkSession
        .builder()
        .appName("BoltDirectExtensionsTest")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.warehouse.dir", warehouseDir.toUri.toString)
        .config("spark.sql.extensions", classOf[BoltSessionExtensions].getName)
        .config(BoltConf.ENABLED_KEY, "true")
        .getOrCreate()
      verifyBoltSessionQuery(session)
    } finally {
      if (session != null) {
        session.stop()
      }
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      BoltSparkPlugin.shutdownExecutor()
      Files.deleteIfExists(warehouseDir)
    }
  }

  test("BoltSparkPlugin automatically wires BoltSessionExtensions and executor runtime", RequiresGpu) {
    val warehouseDir = Files.createTempDirectory("bolt-plugin-warehouse-")
    var session: SparkSession = null
    try {
      session = SparkSession
        .builder()
        .appName("BoltPluginWiringTest")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.warehouse.dir", warehouseDir.toUri.toString)
        .config("spark.plugins", classOf[BoltSparkPlugin].getName)
        .config(BoltConf.ENABLED_KEY, "true")
        .getOrCreate()
      BoltSparkPlugin.isExecutorInitialized shouldBe true
      session.sparkContext.getConf.get("spark.sql.extensions", "") should include(
        classOf[BoltSessionExtensions].getName)
      verifyBoltSessionQuery(session)
    } finally {
      if (session != null) {
        session.stop()
      }
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      Files.deleteIfExists(warehouseDir)
    }
  }
}
