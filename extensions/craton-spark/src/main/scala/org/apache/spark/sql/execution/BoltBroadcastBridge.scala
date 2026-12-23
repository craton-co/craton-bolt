// SPDX-License-Identifier: Apache-2.0
package org.apache.spark.sql.execution

import scala.collection.mutable.ArrayBuffer

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.execution.joins.HashedRelation

/**
 * Package-level bridge to Spark's `private[execution]` `HashedRelation`, so Bolt can
 * read the build rows out of the broadcast Spark already built for the hash join
 * instead of broadcasting the build side a second time.
 */
object BoltBroadcastBridge {

  /**
   * All build rows of a broadcast value: an `Array[InternalRow]` (identity broadcast)
   * or a `HashedRelation`. A `HashedRelation` omits rows with NULL join keys; those rows
   * never match, and broadcast hash joins never preserve the build side, so no join
   * result needs them.
   */
  def buildRows(value: Any): Array[InternalRow] = value match {
    case rows: Array[InternalRow] => rows
    case relation: HashedRelation =>
      val readOnly = relation.asReadOnlyCopy()
      val out = ArrayBuffer.empty[InternalRow]
      readOnly.keys().foreach(key => readOnly.get(key).foreach(row => out += row.copy()))
      out.toArray
    case other =>
      throw new UnsupportedOperationException(
        s"Unsupported broadcast payload ${other.getClass.getName}; expected Array[InternalRow] or HashedRelation")
  }
}
