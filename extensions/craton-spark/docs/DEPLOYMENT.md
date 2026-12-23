<!-- SPDX-License-Identifier: Apache-2.0 -->

# Deployment Runbook

This guide covers packaging and running `craton-spark-plugin_2.12-0.1.0.jar` on Apache Spark
`3.5.3` clusters with CratonVM and NVIDIA GPUs.

---

## 1. Prerequisites

- Apache Spark `3.5.3` (Scala `2.12`)
- OpenJDK `17+` or CratonVM (`--gpu` for shared CUDA Primary Context co-tenancy)
- NVIDIA GPU (`sm_70` Volta or newer) with CUDA Driver 12+ (`libcuda.so` / `nvcuda.dll`)
- `craton-spark-plugin_2.12-0.1.0.jar` built with `mvn -Pbuild-native package`, which bundles
  `NATIVE/<os-arch>/[lib]craton_spark_jni.*` for the build platform

---

## 2. Classpath, JVM Flags and JDK 21+

Put the plugin JAR on **`spark.driver.extraClassPath` and `spark.executor.extraClassPath`**, not only
on `--jars` and not inside `$SPARK_HOME/jars`:

- The JAR carries a JDK 21+ compatible copy of Arrow's `org.apache.arrow.memory.util.MemoryUtil`
  (`DirectByteBuffer(long, long)`) and a Windows-safe `org.apache.arrow.c.jni.JniLoader`. Classes
  from `--jars` are loaded after Spark's own `arrow-memory-core`, and the order inside
  `$SPARK_HOME/jars` is undefined, so the override may be ignored. `extraClassPath` entries come first.
- The executor logs a warning when `MemoryUtil` was loaded from somewhere else on JDK 21+.

Arrow needs the standard Spark `--add-opens` flags on JDK 17+ (see `jvm.opens.args` in `pom.xml`)
for driver and executors.

The native library is loaded in this order: system property `craton.spark.jni.path` or environment
variable `CRATON_SPARK_JNI_LIB_PATH` (must load if set), the copy bundled in the JAR (extracted to a
private temp directory; stale extractions are cleaned up), then `java.library.path`.

---

## 3. `spark-submit` Example

```bash
export JAVA_HOME=/opt/cratonvm

spark-submit \
  --master k8s://https://cluster.local:6443 \
  --conf spark.driver.extraClassPath=/opt/craton/craton-spark-plugin_2.12-0.1.0.jar \
  --conf spark.executor.extraClassPath=/opt/craton/craton-spark-plugin_2.12-0.1.0.jar \
  --conf spark.plugins=ar.com.craton.spark.BoltSparkPlugin \
  --conf spark.executor.resource.gpu.amount=1 \
  --conf spark.task.resource.gpu.amount=0.25 \
  --conf "spark.executor.extraJavaOptions=--gpu --add-opens=java.base/java.nio=ALL-UNNAMED" \
  --conf spark.craton.bolt.vram.fraction=0.65 \
  your-spark-job.jar
```

`BoltDriverPlugin` registers `BoltSessionExtensions` in `spark.sql.extensions`, so no application
code changes are required. Bolt drives one GPU per executor; keep `spark.executor.resource.gpu.amount=1`.

`BoltGpuTableCache` (resident GPU tables) works only in `local[*]` mode and refuses to run elsewhere.

---

## 4. Verifying Activation

1. `df.explain("formatted")` shows fused stages as `BoltFusedExec [<stage kind>] (<SQL>)`.
2. With `spark.craton.bolt.fallback.log=true`, the INFO log of
   `ar.com.craton.spark.rules.BoltValidator` says why each candidate stayed on Spark CPU.
3. The Spark SQL UI shows `Bolt GPU compile time`, `Bolt GPU kernel time`, `Bolt PCIe transfer
   bytes`, `Bolt kernel cache hits`, `Bolt host fallbacks` and `Bolt broadcast uploads`.
4. To disable offload without removing the JAR, set `spark.craton.bolt.enabled=false` (also per
   session with `spark.conf.set`).
