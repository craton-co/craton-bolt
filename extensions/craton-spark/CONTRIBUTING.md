<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing to `craton-spark`

Thank you for your interest in contributing to **craton-spark**, developed and maintained by
[Craton Software Company](https://craton.com.ar).

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Development Setup

### Prerequisites

- **JDK**: Java 17 or newer (`maven.compiler.release = 17` in `pom.xml`), or CratonVM (`--gpu`) for GPU execution.
- **Apache Maven**: `3.8+`.
- **Scala / Spark target**: Scala `2.12.20`, Apache Spark `3.5.3`, Apache Arrow `12.0.1`.
- **Sibling `craton-spark-jni` checkout**: Expected at `../craton-spark-jni` (see [`pom.xml`](pom.xml) `native.jni.dir`).

### Building & Testing

```bash
# Build native JNI library from sibling ../craton-spark-jni (or build with -Pbuild-native)
mvn -Pbuild-native test-compile

# Run ScalaTest suites (scalatest-maven-plugin)
mvn test

# Package shaded Spark plugin JAR (craton-spark-plugin_2.12-0.1.0.jar)
mvn -Pbuild-native package
```

For CPU-only environments without a GPU, build `../craton-spark-jni` with
`cargo build --release --no-default-features --features cuda-stub` before running `mvn test`.

---

## Coding Standards

1. **SPDX License Headers**:
   Every source file should use the Apache-2.0 license header; documentation files
   start with `<!-- SPDX-License-Identifier: Apache-2.0 -->`.
2. **Test Expectations**:
   - Suites live in `src/test/scala/ar/com/craton/spark/` using `org.scalatest.funsuite.AnyFunSuite`
     and `org.scalatest.matchers.should.Matchers`.
   - Differential tests compare `spark.craton.bolt.enabled=false` vs `true` across `NULL`s,
     `NaN`/`-0.0`, `Decimal`, and empty partitions.
   - Off-heap Arrow `BufferAllocator` tests assert zero leaked bytes (`allocator.getAllocatedMemory shouldBe 0`).

---

## Issues, Governance & Releases

- Issues: [GitHub Issues](https://github.com/craton-co/craton-spark/issues).
- Roadmap: [`ROADMAP.md`](ROADMAP.md).
- Maintainers and review process: [`MAINTAINERS.md`](MAINTAINERS.md), [`CODEOWNERS`](CODEOWNERS).
- Release checklist: [`RELEASING.md`](RELEASING.md).

## Developer Certificate of Origin (DCO)

All source contributions are licensed under the [Apache License, Version 2.0](LICENSE) (note that
combined plugin JARs bundling `libcraton_spark_jni` compiled with `craton-bolt` are subject to
upstream `craton-bolt` `AGPL-3.0-only` terms; see [`NOTICE`](NOTICE)). Sign off every commit with
`git commit -s` to certify the [`DCO`](DCO):

```text
Signed-off-by: Your Name <your.email@example.com>
```
