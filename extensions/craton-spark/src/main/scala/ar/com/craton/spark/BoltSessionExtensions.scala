// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import ar.com.craton.spark.exec.BoltGpuScanStrategy
import ar.com.craton.spark.rules.BoltColumnarRule
import org.apache.spark.sql.SparkSessionExtensions

/**
 * Spark SQL session extension registering {@link BoltColumnarRule} and
 * {@link BoltGpuScanStrategy}.
 */
class BoltSessionExtensions extends (SparkSessionExtensions => Unit) {

  override def apply(extensions: SparkSessionExtensions): Unit = {
    extensions.injectPlannerStrategy(_ => BoltGpuScanStrategy)
    extensions.injectColumnar(session => BoltColumnarRule(session))
  }
}
