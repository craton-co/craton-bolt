// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.scalatest.Tag

/** Long-running benchmark; excluded from `mvn test` unless the `bench` profile is active. */
object Benchmark extends Tag("ar.com.craton.spark.Benchmark")
