# `craton-spark`

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

An Apache Spark SQL Catalyst columnar plugin (`craton-spark-plugin_2.12`) that fuses eligible
Spark physical plan subtrees into GPU-executed SQL via **[Craton Bolt](https://github.com/craton-co/craton-bolt)** (`0.16.0`) and **[craton-spark-jni](https://github.com/craton-co/craton-spark-jni)**, developed by **[Craton Software Company](https://craton.com.ar)**.

---

## Overview

- **Catalyst fusion (`BoltColumnarRule`)**: contiguous `FilterExec` / `ProjectExec`, `HashAggregateExec`,
  `SortExec` and `BroadcastHashJoinExec` subtrees become one `BoltFusedExec` each.
- **Exact-semantics admission (`BoltPlanEmitter` + `BoltValidator`)**: a stage is offloaded only if it
  lowers to Bolt SQL with Spark's semantics (NaN ordering, aggregate buffers, overflow, ANSI), Bolt's
  `planned_execution_tier()` is `Gpu` (or `Hybrid` when allowed), and Bolt's output types equal Spark's.
  Everything else stays on Spark CPU.
- **Arrow C Data Interface**: column-wise coalescing into Arrow, zero-copy across JNI, memory
  reserved in Spark's execution pool, deterministic cleanup on task completion.
- **Broadcast joins**: Spark's own broadcast is reused (also under AQE) and registered once per executor.
- **CUDA co-tenancy**: shares the GPU's CUDA Primary Context with CratonVM (`--gpu` / `gpu4j`).

---

## Requirements

- **Apache Spark**: `3.5.3` (Scala `2.12.20`)
- **Java**: JDK `17+` (or CratonVM with `--gpu`); on JDK 21+ deploy the JAR on `extraClassPath` (see
  [Deployment](docs/DEPLOYMENT.md))
- **Native bridge**: sibling `../craton-spark-jni`, built against `craton-bolt` `0.16.0`
- **GPU**: NVIDIA GPU (`sm_70` Volta or newer) with CUDA driver 12+ (or `cuda-stub` for CPU-only testing)

---

## Quick Start

```bash
spark-submit \
  --conf spark.driver.extraClassPath=target/craton-spark-plugin_2.12-0.1.0.jar \
  --conf spark.executor.extraClassPath=target/craton-spark-plugin_2.12-0.1.0.jar \
  --conf spark.plugins=ar.com.craton.spark.BoltSparkPlugin \
  your-app.jar
```

## Building & Testing

```bash
# Build sibling craton-spark-jni and run the test suites (benchmarks are skipped)
mvn -Pbuild-native test

# Also run the tagged benchmarks
mvn -Pbench test -Dsuites=ar.com.craton.spark.BoltBenchmarkSuite

# Package the shaded plugin JAR
mvn -Pbuild-native package -DskipTests
```

Verification status and measurements are recorded in the [Changelog](CHANGELOG.md).

---

## Documentation & Governance

- [Architecture](docs/ARCHITECTURE.md) (with glossary)
- [Configuration](docs/CONFIGURATION.md)
- [SQL & Type Support](docs/SQL_SUPPORT.md)
- [Deployment Runbook](docs/DEPLOYMENT.md)
- [CratonVM `gpu4j` Interoperability](docs/GPU4J_INTEROP.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Roadmap](ROADMAP.md) & [GitHub Issues](https://github.com/craton-co/craton-spark/issues)
- [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Support](SUPPORT.md), [Maintainers](MAINTAINERS.md), [Releasing](RELEASING.md)

---

## License

- The Scala and Java source code in `craton-spark` is licensed under the **[Apache License, Version 2.0](LICENSE)**.
- Combined distributions bundling `libcraton_spark_jni` link against upstream **`craton-bolt`**, which is licensed under **`AGPL-3.0-only`**. See [`NOTICE`](NOTICE) for details.
