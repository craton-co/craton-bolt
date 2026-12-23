// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import ar.com.craton.spark.jni.{BoltJniBridge, NativeLoader}
import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.api.plugin.{DriverPlugin, ExecutorPlugin, PluginContext, SparkPlugin}
import org.apache.spark.sql.util.BoltSparkBridge
import org.slf4j.LoggerFactory

import java.nio.file.{Files, Paths}
import java.util
import java.util.Collections

/**
 * Spark plugin entrypoint wiring driver Catalyst extension injection and executor-side
 * CUDA primary context / Bolt runtime lifecycle.
 */
class BoltSparkPlugin extends SparkPlugin {

  override def driverPlugin(): DriverPlugin = new BoltDriverPlugin()

  override def executorPlugin(): ExecutorPlugin = new BoltExecutorPlugin()
}

object BoltSparkPlugin {

  private val log = LoggerFactory.getLogger(classOf[BoltSparkPlugin])
  private val lifecycleLock = new AnyRef

  @volatile private var executorInitialized: Boolean = false
  @volatile private var recordedConf: Option[SparkConf] = None
  @volatile private var recordedGpuDeviceId: Int = 0

  /**
   * Records executor startup settings for lazy initialization if {@code spark.craton.bolt.enabled}
   * was {@code false} at startup and toggled {@code true} later in a live session.
   */
  private[spark] def recordStartupConfig(conf: SparkConf, gpuDeviceId: Int): Unit = {
    lifecycleLock.synchronized {
      recordedConf = Some(conf.clone())
      recordedGpuDeviceId = gpuDeviceId
    }
  }

  /**
   * Idempotently initializes the native Bolt executor runtime if not yet initialized.
   */
  def ensureExecutorInitialized(conf: SparkConf, gpuDeviceId: Int): Unit = {
    if (executorInitialized) {
      return
    }
    lifecycleLock.synchronized {
      if (executorInitialized) {
        return
      }
      val vramLimitBytes = BoltConf.vramLimitBytes(conf)
      val vramFraction = BoltConf.vramFraction(conf)
      val ptxCacheEnabled = BoltConf.ptxCacheEnabled(conf)
      val allowHybrid = BoltConf.allowHybrid(conf)
      val ptxCacheDir = resolvePtxCacheDir(conf, ptxCacheEnabled)

      NativeLoader.load()
      BoltJniBridge.initExecutor(
        gpuDeviceId,
        vramLimitBytes,
        vramFraction,
        ptxCacheDir,
        ptxCacheEnabled,
        allowHybrid
      )
      recordedConf = Some(conf.clone())
      recordedGpuDeviceId = gpuDeviceId
      executorInitialized = true
      log.info(
        s"Initialized Bolt executor on GPU $gpuDeviceId " +
          s"(vramLimitBytes=$vramLimitBytes, vramFraction=$vramFraction, " +
          s"ptxCacheEnabled=$ptxCacheEnabled, ptxCacheDir=$ptxCacheDir, allowHybrid=$allowHybrid)"
      )
    }
  }

  /**
   * Lazily initializes using the {@link SparkConf} and GPU id captured at executor startup.
   */
  def ensureExecutorInitialized(): Unit = {
    if (executorInitialized) {
      return
    }
    lifecycleLock.synchronized {
      if (executorInitialized) {
        return
      }
      val conf = recordedConf.getOrElse(new SparkConf(false))
      ensureExecutorInitialized(conf, recordedGpuDeviceId)
    }
  }

  def isExecutorInitialized: Boolean = executorInitialized

  private[spark] def shutdownExecutor(): Unit = {
    lifecycleLock.synchronized {
      recordedConf = None
      recordedGpuDeviceId = 0
      if (!executorInitialized) {
        return
      }
      executorInitialized = false
      try {
        BoltJniBridge.shutdownExecutor()
      } catch {
        case e: Throwable =>
          log.warn(s"Error shutting down Bolt native executor: ${e.getMessage}", e)
      } finally {
        ar.com.craton.spark.exec.BoltBroadcastRegistry.clear()
      }
    }
  }

  /**
   * The plugin jar ships a JDK 21+ compatible copy of Arrow's `MemoryUtil`. Spark loads its
   * own `arrow-memory-core` first unless the plugin jar is on `extraClassPath`, which breaks
   * Arrow's `DirectByteBuffer` path on JDK 21+.
   */
  private[spark] def warnIfArrowOverrideShadowed(): Unit = {
    def origin(c: Class[_]): String =
      Option(c.getProtectionDomain.getCodeSource).map(_.getLocation.toString).getOrElse("<bootstrap>")
    val memoryUtil = origin(classOf[org.apache.arrow.memory.util.MemoryUtil])
    val plugin = origin(classOf[BoltSparkPlugin])
    if (memoryUtil != plugin && Runtime.version().feature() >= 21) {
      log.warn(s"Arrow MemoryUtil was loaded from $memoryUtil, not from the Bolt plugin jar $plugin. " +
        "On JDK 21+ put the plugin jar on spark.driver.extraClassPath and spark.executor.extraClassPath.")
    }
  }

  /**
   * Deterministically selects a single GPU ordinal for this executor.
   *
   * Uses `spark.craton.bolt.gpu.deviceOrdinal` when explicitly configured; otherwise picks the
   * smallest valid non-negative integer address in `gpuAddresses` (sorted numerically), defaulting
   * to `0` if none are valid. Logs a warning with all assigned addresses when >1 GPU is present.
   */
  private[spark] def selectGpuDeviceId(conf: SparkConf, gpuAddresses: Seq[String]): Int = {
    val cleaned = Option(gpuAddresses)
      .getOrElse(Seq.empty)
      .map(a => Option(a).map(_.trim).getOrElse(""))
      .filter(_.nonEmpty)
    BoltConf.gpuDeviceOrdinal(conf) match {
      case Some(explicit) =>
        if (cleaned.length > 1) {
          log.warn(s"Executor owns GPUs [${cleaned.sorted.mkString(", ")}]; using explicit " +
            s"${BoltConf.GPU_DEVICE_ORDINAL_KEY}=$explicit. " +
            "Configure spark.executor.resource.gpu.amount=1 to avoid idle GPUs.")
        }
        explicit
      case None =>
        val valid = cleaned.flatMap { raw =>
          try {
            val id = raw.toInt
            if (id >= 0) Some(id) else None
          } catch {
            case _: NumberFormatException => None
          }
        }.sorted.distinct
        if (cleaned.length > 1) {
          // Bolt allows one Engine per process, so an executor drives exactly one GPU.
          val chosen = valid.headOption.getOrElse(0)
          log.warn(s"Executor owns GPUs [${cleaned.sorted.mkString(", ")}]; deterministically selecting GPU $chosen. " +
            s"Set ${BoltConf.GPU_DEVICE_ORDINAL_KEY} to override or configure spark.executor.resource.gpu.amount=1 to avoid idle GPUs.")
        }
        valid.headOption match {
          case Some(id) => id
          case None =>
            if (cleaned.nonEmpty) {
              log.warn(s"No valid non-negative integer GPU resource address in [${cleaned.mkString(", ")}], defaulting to GPU device 0")
            }
            0
        }
    }
  }

  private[spark] def resolvePtxCacheDir(conf: SparkConf, ptxCacheEnabled: Boolean): String = {
    val configured = BoltConf.ptxCacheDir(conf).trim
    val cacheDir = if (configured.nonEmpty) {
      configured
    } else {
      val localRoots = sys.env
        .get("SPARK_LOCAL_DIRS")
        .orElse(conf.getOption("spark.local.dir"))
      val cacheLeaf = localRoots match {
        case Some(_) => "bolt_ptx_cache"
        case None =>
          val user = System.getProperty("user.name", "user").replaceAll("[^A-Za-z0-9_.-]", "_")
          s"bolt_ptx_cache_$user"
      }
      val base = localRoots
        .getOrElse(System.getProperty("java.io.tmpdir", "."))
        .split(",").map(_.trim).find(_.nonEmpty).getOrElse(".")
      Paths.get(base, cacheLeaf).toAbsolutePath.toString
    }

    if (ptxCacheEnabled) {
      try {
        Files.createDirectories(Paths.get(cacheDir))
      } catch {
        case e: Exception =>
          log.warn(s"Could not create Bolt PTX cache directory '$cacheDir': ${e.getMessage}")
      }
    }
    cacheDir
  }
}

private[spark] final class BoltDriverPlugin extends DriverPlugin {

  private val log = LoggerFactory.getLogger(classOf[BoltDriverPlugin])
  private val extensionsKey = "spark.sql.extensions"

  override def init(sc: SparkContext, pluginContext: PluginContext): util.Map[String, String] = {
    val extClass = classOf[BoltSessionExtensions].getName
    // Use sc.getConf to read safely and BoltSparkBridge.sparkConf(sc) to mutate live SparkContext conf.
    val current = sc.getConf.get(extensionsKey, "")
    val entries = current.split(",").map(_.trim).filter(_.nonEmpty)
    if (!entries.contains(extClass)) {
      val updated = (entries :+ extClass).mkString(",")
      BoltSparkBridge.sparkConf(sc).set(extensionsKey, updated)
      log.info(s"Registered $extClass in $extensionsKey")
    }
    Collections.emptyMap[String, String]()
  }
}

private[spark] final class BoltExecutorPlugin extends ExecutorPlugin {

  private val log = LoggerFactory.getLogger(classOf[BoltExecutorPlugin])

  override def init(ctx: PluginContext, extraConf: util.Map[String, String]): Unit = {
    val conf = ctx.conf()
    BoltSparkPlugin.warnIfArrowOverrideShadowed()
    val gpuDeviceId = resolveGpuDeviceId(ctx)
    BoltSparkPlugin.recordStartupConfig(conf, gpuDeviceId)
    if (!BoltConf.isEnabled(conf)) {
      log.info(s"Craton Bolt executor init deferred because ${BoltConf.ENABLED_KEY}=false")
      return
    }
    BoltSparkPlugin.ensureExecutorInitialized(conf, gpuDeviceId)
  }

  override def shutdown(): Unit = {
    BoltSparkPlugin.shutdownExecutor()
  }

  private def resolveGpuDeviceId(ctx: PluginContext): Int = {
    val resources = ctx.resources()
    val addresses: Seq[String] =
      if (resources == null) Seq.empty
      else {
        val gpuRes = resources.get("gpu")
        if (gpuRes == null || gpuRes.addresses == null) Seq.empty
        else gpuRes.addresses.toSeq
      }
    BoltSparkPlugin.selectGpuDeviceId(ctx.conf(), addresses)
  }
}
