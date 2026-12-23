<!-- SPDX-License-Identifier: Apache-2.0 -->

# Getting Support for `craton-spark`

Thank you for using **craton-spark**, maintained by [Craton Software Company](https://craton.com.ar).

---

## 1. Documentation

- **[README.md](README.md)**: Quick start, requirements, and build instructions.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: Catalyst fusion, Arrow FFI data plane, and runtime co-tenancy.
- **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)**: `spark.craton.bolt.*` keys and Spark flags.
- **[docs/SQL_SUPPORT.md](docs/SQL_SUPPORT.md)**: Supported operators, aggregates, expressions, and data types.
- **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**: `spark-submit` and Kubernetes/CratonVM deployment runbook.
- **[docs/GPU4J_INTEROP.md](docs/GPU4J_INTEROP.md)**: CratonVM `gpu4j` device column handover.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**: Benchmark harness and methodology.

## 2. Reporting Bugs

When reporting an issue, include:
1. `craton-spark` and `craton-spark-jni` versions (`BoltJniBridge.ping()` output).
2. Apache Spark version, Scala version, JDK / CratonVM version, and OS/CUDA driver version.
3. Minimal DataFrame/SQL reproduction, `spark.craton.bolt.*` settings, and `.explain("formatted")` output.
4. Expected Spark CPU result vs actual Bolt result (or stack trace).

## 3. Security Vulnerabilities

Do **not** open public issues for security vulnerabilities. See [`SECURITY.md`](SECURITY.md) (`security@craton.com.ar`).

## 4. Commercial Support

Contact Craton Software Company:
- **Website**: [https://craton.com.ar](https://craton.com.ar)
- **Support**: [support@craton.com.ar](mailto:support@craton.com.ar)
- **General**: [contact@craton.com.ar](mailto:contact@craton.com.ar)
