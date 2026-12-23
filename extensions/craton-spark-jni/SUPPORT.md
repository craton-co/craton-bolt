<!-- SPDX-License-Identifier: Apache-2.0 -->

# Getting Support for `craton-spark-jni`

Thank you for using **craton-spark-jni**, maintained by [Craton Software Company](https://craton.com.ar).

---

## 1. Documentation

Before filing an issue, review the repository documentation:

- **[README.md](README.md)**: Overview, build features (`cuda` vs `cuda-stub`), and licensing.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: Runtime lifecycle, CUDA primary context sharing, stream pool, and Arrow FFI data plane.
- **[docs/JNI_ABI.md](docs/JNI_ABI.md)**: JNI method signatures, argument contracts, and exception mapping.
- **[docs/FFI_SAFETY.md](docs/FFI_SAFETY.md)**: Arrow C Data Interface ownership rules and panic isolation guarantees.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**: Benchmark methodology and targets.

For Spark-side Catalyst rules, configuration keys, and deployment, see the companion [`craton-spark`](https://github.com/craton-co/craton-spark) repository.

## 2. Reporting Bugs

When opening a bug report, please include:
1. `craton-spark-jni` commit/version and `BoltJniBridge.ping()` output.
2. `craton-bolt` version, CUDA driver/toolkit version, and GPU model (or whether built with `cuda-stub`).
3. OS, architecture, JDK/CratonVM version, and Apache Spark version.
4. Minimal reproduction (SQL query / DataFrame snippet / JNI call) and full stack trace or `BoltNativeException` message.

## 3. Security Vulnerabilities

Do **not** open public issues for security bugs. Follow [`SECURITY.md`](SECURITY.md) (`security@craton.com.ar`).

## 4. Commercial & Enterprise Support

For enterprise deployments, custom CUDA kernel work, or SLA-backed support, contact Craton Software Company:
- **Website**: [https://craton.com.ar](https://craton.com.ar)
- **Support**: [support@craton.com.ar](mailto:support@craton.com.ar)
- **General**: [contact@craton.com.ar](mailto:contact@craton.com.ar)
