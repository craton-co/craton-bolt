// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.exec

import scala.collection.JavaConverters._

import org.apache.arrow.vector.VectorSchemaRoot
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.util.BoltSparkBridge
import org.apache.spark.sql.vectorized.{ColumnVector, ColumnarBatch}

import ar.com.craton.spark.jni.BoltNativeException
import ar.com.craton.spark.rules.BoltSchema

/** Turns a Bolt result imported over the Arrow C Data Interface into a Spark batch. */
private[exec] object BoltOutput {

  /**
   * Wraps `root` without copying. Fails fast when Bolt's column types differ from
   * `expected` (the Spark output types of the fused stage); a stage with no output
   * columns (`expected` empty) only carries a row count.
   */
  def toColumnarBatch(root: VectorSchemaRoot, expected: Seq[DataType]): ColumnarBatch = {
    val actual = BoltSparkBridge.fromArrowSchema(root.getSchema).fields.map(_.dataType).toSeq
    BoltSchema.outputMismatch(actual, expected).foreach(msg => throw new BoltNativeException(msg))
    val cols: Array[ColumnVector] =
      if (expected.isEmpty) Array.empty
      else root.getFieldVectors.asScala.map(v => new BoltArrowColumnVector(v): ColumnVector).toArray
    new ColumnarBatch(cols, root.getRowCount)
  }
}
