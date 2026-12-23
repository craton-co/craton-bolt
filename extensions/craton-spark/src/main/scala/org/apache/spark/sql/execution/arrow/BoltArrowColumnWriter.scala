// SPDX-License-Identifier: Apache-2.0
package org.apache.spark.sql.execution.arrow

import org.apache.arrow.vector.ValueVector
import org.apache.spark.sql.catalyst.expressions.SpecializedGetters

/**
 * Package-level bridge to Spark's per-column `ArrowFieldWriter`, so Bolt can fill
 * variable-width and complex columns one column at a time next to its own bulk
 * copies of fixed-width columns.
 */
final class BoltArrowColumnWriter private (writer: ArrowFieldWriter) {
  def write(row: SpecializedGetters, ordinal: Int): Unit = writer.write(row, ordinal)
  def finish(): Unit = writer.finish()
  def reset(): Unit = writer.reset()
}

object BoltArrowColumnWriter {
  def apply(vector: ValueVector): BoltArrowColumnWriter = new BoltArrowColumnWriter(ArrowWriter.createFieldWriter(vector))
}
