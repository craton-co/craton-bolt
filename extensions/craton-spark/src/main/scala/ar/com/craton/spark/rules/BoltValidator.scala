// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.rules

import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

import scala.collection.JavaConverters._

import com.fasterxml.jackson.databind.ObjectMapper
import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.Attribute

import ar.com.craton.spark.jni.BoltJniBridge
import ar.com.craton.spark.rules.BoltPlanEmitter.FusedSubtree

/**
 * Admission gate for Bolt offload: a stage is admitted only when it lowers to
 * SQL ([[BoltPlanEmitter]]), Bolt's planner places it on an allowed execution
 * tier, and Bolt's output column types are exactly the types Spark expects.
 */
object BoltValidator extends Logging {

  private val MaxTierCacheEntries = 1024
  private val jsonMapper = new ObjectMapper()
  private val tierDecisionCache = new ConcurrentHashMap[(String, String, Boolean), Either[String, TierDecision]]()

  /** Parsed `craton-spark-jni` `TierCheckResult`. */
  final case class TierDecision(
      tier: String,
      eligible: Boolean,
      sql: String,
      reason: String,
      outputTypes: Seq[String])

  /** `Right(payload)` to send to Bolt for `stage`, or `Left(reason)` to keep it on Spark CPU. */
  def admit(stage: FusedSubtree, allowHybrid: Boolean, logFallback: Boolean): Either[String, String] = {
    val result = for {
      sql <- BoltPlanEmitter.emit(stage)
      decision <- checkExecutionTier(stage.inputSchema, sql, allowHybrid, stage.broadcasts)
      _ <- checkOutputTypes(stage.output, decision.outputTypes)
    } yield if (decision.sql.nonEmpty) decision.sql else sql
    result.left.foreach(reason => if (logFallback) logInfo(s"[BoltValidator] Kept on Spark CPU: $reason"))
    result
  }

  /**
   * Asks Bolt's planner which tier `planJsonOrSql` runs on over `inputSchema`;
   * approves `Gpu` (and `Hybrid` when `allowHybrid`), vetoes `Host` so Spark CPU
   * runs it without Arrow FFI transition overhead.
   */
  def checkExecutionTier(
      inputSchema: Seq[Attribute],
      planJsonOrSql: String,
      allowHybrid: Boolean,
      broadcasts: Map[String, Seq[Attribute]] = Map.empty): Either[String, TierDecision] = {
    val schemaJson = BoltSchema.schemaJson(inputSchema, broadcasts)
    val cacheKey = (schemaJson, planJsonOrSql, allowHybrid)
    val cached = tierDecisionCache.get(cacheKey)
    if (cached != null) return cached

    val rawJson =
      try BoltJniBridge.checkExecutionTier(schemaJson, planJsonOrSql, allowHybrid)
      catch {
        // Native planning errors are not cached: they may come from a transient load failure.
        case t: Throwable => return Left(s"BoltJniBridge.checkExecutionTier failed: ${t.getMessage}")
      }

    val decision = parseTierDecision(rawJson)
    val tierUpper = decision.tier.trim.toUpperCase(Locale.ROOT)
    val allowedByTier = tierUpper == "GPU" || (allowHybrid && tierUpper == "HYBRID")
    val result =
      if (decision.eligible && allowedByTier) Right(decision)
      else Left(s"Tier gatekeeper vetoed Bolt offload (tier=${decision.tier}, eligible=${decision.eligible}, " +
        s"allowHybrid=$allowHybrid): ${decision.reason}")
    // shortcut: whole-cache reset at the cap, swap for an LRU if plans ever churn past 1024 shapes.
    if (tierDecisionCache.size() >= MaxTierCacheEntries) tierDecisionCache.clear()
    tierDecisionCache.putIfAbsent(cacheKey, result)
    result
  }

  /** Bolt must return exactly the column types Spark will read; otherwise keep the stage on CPU. */
  private[rules] def checkOutputTypes(expected: Seq[Attribute], actual: Seq[String]): Either[String, Unit] = {
    val expectedTypes = expected.map(a => normalizeType(BoltSchema.boltTypeName(a.dataType)))
    val actualTypes = actual.map(normalizeType)
    if (expectedTypes == actualTypes) Right(())
    else Left(s"Bolt output types [${actual.mkString(", ")}] differ from Spark output types " +
      s"[${expected.map(a => BoltSchema.boltTypeName(a.dataType)).mkString(", ")}]")
  }

  /** Spark `TimestampType` is UTC microseconds whatever zone label Bolt carries through. */
  private def normalizeType(name: String): String =
    if (name.startsWith("Timestamp(Microsecond")) "Timestamp(Microsecond)" else name

  private[rules] def parseTierDecision(rawJson: String): TierDecision = {
    val node = jsonMapper.readTree(rawJson.getBytes(StandardCharsets.UTF_8))
    def text(field: String, default: String): String = Option(node.get(field)).map(_.asText()).getOrElse(default)
    val outputTypes = Option(node.get("output_types")).toSeq.flatMap(_.elements().asScala.map(_.asText()))
    TierDecision(
      tier = text("tier", "Host"),
      eligible = Option(node.get("eligible")).exists(_.asBoolean(false)),
      sql = text("sql", ""),
      reason = text("reason", ""),
      outputTypes = outputTypes)
  }
}
