<!-- SPDX-License-Identifier: Apache-2.0 -->

# `craton-spark` Architecture

This document describes the internal architecture of **`craton-spark`**, developed by
[Craton Software Company](https://craton.com.ar).

---

## 1. Module Overview

`craton-spark` builds one shaded Spark plugin JAR (`craton-spark-plugin_2.12`) targeting Apache Spark
`3.5.3` (Scala `2.12.20`, Arrow `12.0.1`) and bundling `arrow-c-data` plus the native
`craton-spark-jni` library (`NATIVE/<os-arch>/[lib]craton_spark_jni.*`), which links
`craton-bolt` `0.16.0`.

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| `BoltSparkPlugin` | `ar.com.craton.spark.BoltSparkPlugin` | `SparkPlugin`: registers `BoltSessionExtensions` on the driver; initializes/shuts down the native runtime on each executor (lazily via `ensureExecutorInitialized()` when Bolt is enabled mid-session); warns when Arrow's `MemoryUtil` override is shadowed or an executor owns several GPUs. |
| `BoltSessionExtensions` | `ar.com.craton.spark.BoltSessionExtensions` | Injects `BoltColumnarRule` and `BoltGpuScanStrategy`. |
| `BoltConf` | `ar.com.craton.spark.BoltConf` | The one place that parses and validates `spark.craton.bolt.*` (session settings from `SQLConf`, executor settings from `SparkConf`). |
| `BoltColumnarRule` | `ar.com.craton.spark.rules.BoltColumnarRule` | Builds a fused stage for each candidate operator (chaining into an existing `BoltFusedExec` where possible) and replaces it with `BoltFusedExec` when `BoltValidator.admit` accepts it. |
| `BoltPlanEmitter` | `ar.com.craton.spark.rules.BoltPlanEmitter` | **Single source of truth for support**: lowers a fused stage to Bolt SQL and rejects, while lowering, every shape/expression/type whose Bolt semantics differ from Spark's. `emit(stage)` returns `Left(reason)` or `Right(sql)`. |
| `BoltSchema` | `ar.com.craton.spark.rules.BoltSchema` | Supported types, collision-free column names, Bolt type names, tier-check JSON schema, output-type comparison. |
| `BoltValidator` | `ar.com.craton.spark.rules.BoltValidator` | Admission gate: emit → native `checkExecutionTier` (allowed tier) → Bolt output types must equal Spark output types. Caches tier decisions. |
| `BoltFusedExec` | `ar.com.craton.spark.exec.BoltFusedExec` | Columnar operator: runs partitions through `BoltBatchIterator` (or a resident table), publishes SQL metrics, canonicalizes without plan-specific ids so exchanges are reused. |
| `BoltBatchCoalescer` | `ar.com.craton.spark.exec.BoltBatchCoalescer` | Column-wise accumulation of Spark batches into one Arrow root (bulk copies for fixed-width columns, Spark's Arrow field writers for the rest, zero-copy adoption of Arrow batches) with memory reservation. |
| `BoltBatchIterator` | `ar.com.craton.spark.exec.BoltBatchIterator` | Per task: coalesce → export over the Arrow C Data Interface → `executePlanFfi` → import → `BoltOutput`; frees every Arrow resource on completion/cancellation. |
| `BoltOutput` | `ar.com.craton.spark.exec.BoltOutput` | Native → JVM boundary: checks Bolt's result types against the stage's Spark types and wraps the result without copying. |
| `BoltBroadcastRegistry` | `ar.com.craton.spark.exec.BoltBroadcastRegistry` | Registers each broadcast build table once per executor, keeps idle ones in a small LRU. |
| `BoltMemoryConsumer` | `ar.com.craton.spark.memory.BoltMemoryConsumer` | Reserves the staging buffer in Spark's execution memory pool. |
| `BoltGpuTableCache` / `BoltGpuScanExec` | `ar.com.craton.spark.exec` | Local-mode-only resident GPU tables. |
| `BoltGpu4jInterop` | `ar.com.craton.spark.gpu4j.BoltGpu4jInterop` | Exports Spark columns (zero-copy when Arrow-backed) as `GpuDeviceColumn` handles for CratonVM `gpu4j`. |
| `NativeLoader` / `BoltJniBridge` / `ArrowFfi` | `ar.com.craton.spark.jni` | Native library loading with fallbacks, JNI declarations, Arrow C struct ownership helper. |
| Spark bridges | `org.apache.spark.sql.util.BoltSparkBridge`, `org.apache.spark.sql.execution.BoltBroadcastBridge`, `org.apache.spark.sql.execution.arrow.BoltArrowColumnWriter` | Package-level access to Spark internals (`ArrowUtils`, `HashedRelation`, `ArrowFieldWriter`) without reflection. |
| Arrow overrides | `org.apache.arrow.memory.util.MemoryUtil`, `org.apache.arrow.c.jni.JniLoader` | JDK 21+ `DirectByteBuffer(long, long)` fallback and Windows forward-slash resource lookup. Effective only when the plugin JAR precedes Spark's Arrow on the classpath (see `DEPLOYMENT.md`). |

---

## 2. Planning: Fusion and Admission

```text
Spark physical plan
  │  BoltColumnarRule.preColumnarTransitions (bottom-up)
  ▼
fused stage (PipelineStage / AggregateStage / SubqueryAggregateStage / SortStage / BroadcastJoinStage)
  │  BoltValidator.admit
  ├─ BoltPlanEmitter.emit(stage)          → Left(reason): keep Spark operator
  ├─ BoltJniBridge.checkExecutionTier     → Host (or Hybrid with allowHybrid=false): keep Spark operator
  └─ output types == Spark types          → mismatch: keep Spark operator
  ▼
BoltFusedExec(streamChild, buildChildren, stage, payload, ...)
```

Semantics the emitter enforces include: Spark's NaN total order for float comparisons
(`NOT (x = x)` NaN tests), Spark's partial-aggregate buffer layouts (`AVG` sums `COALESCE(x, 0)`),
whole-partition evaluation for non-partial aggregates and subquery aggregates, rejection of
`PartialMerge`, decimal `AVG`, scalar partial `AVG`, ANSI integer arithmetic/narrowing casts,
float → integer casts, and `Decimal(38, _)` sums that Spark would turn into NULL on overflow.
See `SQL_SUPPORT.md`.

For `BroadcastHashJoinExec` the build side stays Spark's own broadcast (`BroadcastExchangeExec`,
`ReusedExchangeExec` or AQE `BroadcastQueryStageExec`); tasks read the build rows back out of the
`HashedRelation`. `postColumnarTransitions` strips the `RowToColumnarExec` Spark inserts around
broadcast children, which are consumed through `executeBroadcast()`.

---

## 3. Data Plane and Cleanup

- Each task owns a child Arrow allocator, a `BoltBatchCoalescer`, and a `BoltMemoryConsumer`.
  The coalescer's reservation grows with the buffer; when Spark refuses, a streaming stage
  dispatches early and a whole-partition stage fails with a `SparkOutOfMemoryError` that names the
  remedy, instead of exhausting the executor.
- Buffers handed to Bolt are dropped after the call, never reused in place: Bolt may return input
  columns zero-copy as output columns.
- `ensureExecutorInitialized()` runs before any Arrow export, and `ArrowFfi.closeExported` releases an
  exported array that native code never imported, so failures do not leak off-heap memory.
- A `TaskContext` completion listener closes the iterator, the last output root, the allocator and
  the broadcast references even on cancellation.
- Native execution returns `[compileNs, kernelNs, pcieBytes, cacheHits, hostFallbacks, rowsIn, rowsOut,
  tier]`; the first seven are SQL metrics, plus `Bolt broadcast uploads`.

---

## 4. Glossary

| Term | Meaning |
| :--- | :--- |
| Fused stage | A contiguous Spark subtree (Filter/Project chain, aggregate, sort, broadcast join) lowered to one Bolt SQL statement. |
| Payload | The SQL text (as returned by the native tier check) that a `BoltFusedExec` runs per batch. |
| Tier | Bolt's planned execution placement: `Gpu`, `Hybrid` (GPU + host) or `Host`. |
| Admission | `BoltValidator.admit`: emit + allowed tier + identical output types. |
| Streaming vs full partition | Whether a stage may run per coalesced batch (Filter/Project, partial aggregates) or must see the whole partition at once (Sort, Final/Complete aggregates, subquery aggregates). |
| Coalescing | Accumulating Spark batches into one Arrow root of up to `targetBatchRows` rows / 128 MiB. |
| Resident table | A DataFrame uploaded once into Bolt VRAM (`BoltGpuTableCache`, local mode only). |
