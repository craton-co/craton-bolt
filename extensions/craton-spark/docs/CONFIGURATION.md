<!-- SPDX-License-Identifier: Apache-2.0 -->

# Configuration Reference (`BoltConf`)

All plugin settings are parsed in `ar.com.craton.spark.BoltConf` and can be passed via
`spark-submit --conf <key>=<value>` or `SparkSession.builder.config(...)`. Values are trimmed;
an invalid value fails with a message naming the key.

**Session settings** are read for every query from the session conf, so `spark.conf.set(...)`
takes effect on the next query. **Executor settings** are read once when an executor initializes
Bolt.

| Key | Scope | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `spark.craton.bolt.enabled` | Session (+ executor start) | `Boolean` | `true` | Master switch for `BoltColumnarRule`. When `false` at executor start, native initialization is deferred until the first Bolt task. |
| `spark.craton.bolt.allowHybrid` | Session (+ executor start) | `Boolean` | `true` | Offload stages that Bolt plans as `Hybrid` (GPU + host). `false` offloads `Gpu`-only stages. |
| `spark.craton.bolt.targetBatchRows` | Session | `Int` | `4194304` | Rows accumulated per Bolt call for streaming stages (Filter/Project, partial aggregates); a batch is also dispatched at 128 MiB. Must be `> 0`. Sort and non-partial aggregates always buffer the whole partition. |
| `spark.craton.bolt.fallback.log` | Session | `Boolean` | `true` | Log (INFO, logger `ar.com.craton.spark.rules.BoltValidator`) why a stage stayed on Spark CPU. |
| `spark.craton.bolt.residentScan.partitions` | Session | `Int` | `1` | Partition count used by `BoltFusedExec` over resident GPU tables (`>= 1`). Keep `1` until native `executeResidentPlanFfi` supports partition slicing. |
| `spark.craton.bolt.shuffle.enabled` | Session | `Boolean` | `false` | Opt-in flag reserved for Bolt GPU shuffle integration (`false` by default). |
| `spark.craton.bolt.gpu.deviceOrdinal` | Executor | `Int` | unset | Explicit GPU device ordinal override (`>= 0`). When unset, selects the numerically smallest valid GPU address assigned to the executor (or `0`). |
| `spark.craton.bolt.vram.fraction` | Executor | `Double` | `0.65` | Fraction of device VRAM Bolt may use, `(0.0, 1.0]`; the rest stays for CratonVM `--gpu` / `gpu4j`. |
| `spark.craton.bolt.vram.limitBytes` | Executor | `Long` | `0` | Hard VRAM cap in bytes (`>= 0`); `0` derives the limit from `vram.fraction`. |
| `spark.craton.bolt.ptxCache.enabled` | Executor | `Boolean` | `true` | Persist compiled PTX across tasks and executor restarts. |
| `spark.craton.bolt.ptxCache.dir` | Executor | `String` | `""` | PTX cache directory. Empty: `<first SPARK_LOCAL_DIRS entry>/bolt_ptx_cache` (falling back to `spark.local.dir`, then `java.io.tmpdir`). |

---

## Related Spark Configurations

- **`spark.plugins`** must include `ar.com.craton.spark.BoltSparkPlugin`. `BoltDriverPlugin` adds
  `ar.com.craton.spark.BoltSessionExtensions` to `spark.sql.extensions`.
- **`spark.memory.offHeap.enabled` / `spark.memory.offHeap.size`**: Bolt reserves its Arrow staging
  buffer in Spark's execution memory pool (off-heap when enabled, on-heap otherwise). If a
  whole-partition stage (Sort, Final aggregate) cannot get the memory, the task fails with a
  `SparkOutOfMemoryError` that suggests raising `spark.sql.shuffle.partitions` or executor memory.
- **`spark.sql.ansi.enabled`**: ANSI integer arithmetic and narrowing casts stay on Spark CPU (Bolt
  wraps on overflow). See `SQL_SUPPORT.md`.
- **`spark.sql.adaptive.enabled`**: broadcast hash joins offload with AQE on and off; the build side
  is Spark's own broadcast either way.
- **`spark.executor.resource.gpu.amount`**: use `1`. Bolt drives one GPU per executor process and
  logs a warning when an executor owns more.
