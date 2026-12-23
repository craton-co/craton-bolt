// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.rules

import java.util.{ArrayList => JArrayList, LinkedHashMap => JLinkedHashMap}

import com.fasterxml.jackson.databind.ObjectMapper
import org.apache.spark.sql.catalyst.expressions.{Attribute, ExprId}
import org.apache.spark.sql.types._

/**
 * The one place that decides how Spark columns look on the Bolt side:
 * which Spark types Bolt supports, the SQL identifier of each column, and the
 * JSON schema handed to the native tier check.
 */
object BoltSchema {

  val MaxDecimalPrecision = 38

  private val jsonMapper = new ObjectMapper()

  /** `None` when Bolt supports `dt`, otherwise the reason it does not. */
  def unsupportedTypeReason(dt: DataType): Option[String] = dt match {
    case BooleanType | IntegerType | LongType | FloatType | DoubleType |
        StringType | DateType | TimestampType =>
      None
    case d: DecimalType if d.precision <= MaxDecimalPrecision =>
      None
    case d: DecimalType =>
      Some(s"Decimal(${d.precision}, ${d.scale}) exceeds Decimal128 max precision $MaxDecimalPrecision")
    case ByteType | ShortType =>
      Some(s"${dt.simpleString} is not natively supported by Bolt compute kernels")
    case BinaryType | _: StructType | _: MapType | _: ArrayType =>
      Some(s"Nested/binary type ${dt.simpleString} is unsupported for Bolt GPU compute")
    case other =>
      Some(s"Unsupported Spark data type: ${other.simpleString}")
  }

  /** First unsupported column of `attributes`, as a rejection reason. */
  def firstUnsupportedColumn(attributes: Seq[Attribute]): Option[String] =
    attributes.iterator
      .map(a => unsupportedTypeReason(a.dataType).map(r => s"Column '${a.name}' has unsupported type: $r"))
      .collectFirst { case Some(r) => r }

  /** Collision-free Bolt identifier for `attr`, keyed by its globally unique `ExprId`. */
  def uniqueColName(attr: Attribute): String = {
    val safeName = attr.name.replaceAll("[^A-Za-z0-9_]", "_")
    s"${safeName}__id${attr.exprId.id}"
  }

  /**
   * Maps each `ExprId` in `attributes` to `attr.name` when that name is unique in
   * the relation, and to `uniqueColName(attr)` only when names collide
   * (`sum` + `sum`, self-joins).
   */
  def colNames(attributes: Seq[Attribute]): Map[ExprId, String] = {
    val nameCounts = attributes.groupBy(_.name).map { case (n, as) => n -> as.size }
    attributes.map { attr =>
      val resolved = if (nameCounts(attr.name) > 1) uniqueColName(attr) else attr.name
      attr.exprId -> resolved
    }.toMap
  }

  /** `StructType` with collision-free names so Arrow export never sees duplicates. */
  def toUniqueArrowStructType(attributes: Seq[Attribute]): StructType = {
    val names = colNames(attributes)
    StructType(attributes.map(a => StructField(names(a.exprId), a.dataType, a.nullable, a.metadata)))
  }

  /** Bolt type name, matching `craton-spark-jni` `plan_bridge::spark_type_to_bolt`. */
  def boltTypeName(dt: DataType): String = dt match {
    case BooleanType => "Bool"
    case IntegerType => "Int32"
    case LongType => "Int64"
    case FloatType => "Float32"
    case DoubleType => "Float64"
    case StringType => "Utf8"
    case DateType => "Date32"
    case TimestampType => "Timestamp(Microsecond, UTC)"
    case d: DecimalType => s"Decimal128(${d.precision}, ${d.scale})"
    case other => other.simpleString
  }

  /**
   * Checks a Bolt result batch against the Spark types the plan promised, at the
   * native → JVM boundary. `None` when they match column for column.
   */
  def outputMismatch(actual: Seq[DataType], expected: Seq[DataType]): Option[String] = {
    // Bolt may drop the zone label; Spark reads both timestamp flavours as UTC microseconds.
    def norm(dt: DataType): DataType = if (dt == TimestampNTZType) TimestampType else dt
    if (expected.isEmpty || actual.map(norm) == expected.map(norm)) None
    else Some(s"Bolt returned columns [${actual.map(_.simpleString).mkString(", ")}] " +
      s"but Spark expects [${expected.map(_.simpleString).mkString(", ")}]")
  }

  /** JSON input schema (plus broadcast table schemas) for `BoltJniBridge.checkExecutionTier`. */
  def schemaJson(attributes: Seq[Attribute], broadcasts: Map[String, Seq[Attribute]] = Map.empty): String = {
    val root = new JLinkedHashMap[String, Any]()
    root.put("fields", fieldsJson(attributes))
    if (broadcasts.nonEmpty) {
      val bcMap = new JLinkedHashMap[String, Any]()
      broadcasts.foreach { case (table, attrs) => bcMap.put(table, fieldsJson(attrs)) }
      root.put("broadcasts", bcMap)
    }
    jsonMapper.writeValueAsString(root)
  }

  private def fieldsJson(attributes: Seq[Attribute]): JArrayList[JLinkedHashMap[String, Any]] = {
    val names = colNames(attributes)
    val fields = new JArrayList[JLinkedHashMap[String, Any]](attributes.size)
    attributes.foreach { a =>
      val field = new JLinkedHashMap[String, Any]()
      field.put("name", names(a.exprId))
      field.put("data_type", boltTypeName(a.dataType))
      field.put("nullable", Boolean.box(a.nullable))
      fields.add(field)
    }
    fields
  }
}
