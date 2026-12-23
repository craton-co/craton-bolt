// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark

import org.scalatest.Tag

/** ScalaTest tag for tests that execute plans or device exports on a live CUDA GPU runtime. */
object RequiresGpu extends Tag("ar.com.craton.spark.RequiresGpu")
