# Changelog

All notable changes to `craton-spark` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial `craton-spark-plugin_2.12` (`0.1.0`) targeting Apache Spark `3.5.3`, Scala `2.12.20`, and Apache Arrow `12.0.1`.
- Catalyst `ColumnarRule` (`BoltColumnarRule`), validator and tier gatekeeper (`BoltValidator`), SQL/Subplan IR emitter (`BoltPlanEmitter`), and physical operator (`BoltFusedExec`).
- Batch coalescing (`BoltBatchCoalescer`) and task-scoped `TaskContext` cleanup (`BoltBatchIterator`).
- `org.apache.spark.sql.util.BoltSparkBridge` exposing Spark's `ArrowUtils`, `TaskContext.taskMemoryManager()`, and mutable `sc.conf` cleanly without reflection.
- Shaded packaging (`maven-shade-plugin`) bundling `arrow-c-data` and native `libcraton_spark_jni` libraries under `NATIVE/<os-arch>/`.
- ScalaTest differential, FFI, concurrency, memory, `gpu4j` interop, and benchmark suites.
- Governance, architecture, configuration, SQL support, deployment, `gpu4j` interop, and issue-tracker documentation.

### Verified
- `craton-spark-jni`: `cargo test --release --config "paths=['C:/craton/bolt-spark']"` (**26 passed; 0 failed** across 12 lib unit tests + 14 integration tests); `craton_spark_jni.dll` (`26,710,016` bytes) bundled from `../craton-spark-jni/target/release/` against `craton-bolt 0.14.0` (`craton-bolt-0.14.0-ready`).
- `craton-spark`: `mvn package` on `Spark 3.5.3` / `Scala 2.12.20` / `Arrow 12.0.1` / `JDK 25` (**44 tests run, 44 succeeded, 0 failed, 0 aborted across 12 completed suites**; `@Benchmark` suites excluded by default).
- `mvn package`: shaded `target/craton-spark-plugin_2.12-0.1.0.jar` (`8,575,930` bytes) bundling `org/apache/arrow/memory/util/MemoryUtil.class`, `org/apache/arrow/c/jni/JniLoader.class`, and `NATIVE/windows-x86_64/craton_spark_jni.dll`.
- `BoltBenchmarkSuite` (100,000 rows, Windows 11, RTX 2060, `local[2]`, `mvn -Pbench test -Dsuites=ar.com.craton.spark.BoltBenchmarkSuite`): CPU Filter+Project `94 ms` vs Bolt `101 ms`; CPU GroupBy `123 ms` vs Bolt `127 ms`.
