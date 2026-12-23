<!-- SPDX-License-Identifier: Apache-2.0 -->

# Security Policy

## Supported Versions

Only the latest release on the `0.1.x` line receives security updates.

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Supported |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Report suspected vulnerabilities privately through one of the following channels:

1. **GitHub Private Vulnerability Reporting**: Open a private advisory in the `craton-spark-jni` repository on GitHub.
2. **Email**: Contact the Craton Software Company security team at
   **`security@craton.com.ar`** with the subject line `[SECURITY] craton-spark-jni: <brief summary>`.

Please include:
- A description of the vulnerability and its potential impact (crash/SIGABRT, memory corruption, arbitrary file access, or incorrect query results).
- Minimal reproduction steps (Scala/Java test case, Arrow FFI payload, or SQL plan).
- Versions of `craton-spark-jni`, `craton-bolt`, Apache Spark, JVM/CratonVM, OS, and CUDA driver.

### Response Timeline

- **Acknowledgement**: Within **48 hours** of receipt.
- **Initial Assessment & Triage**: Within **5 business days**.
- **Remediation & Coordinated Disclosure**: Within **30–90 days** depending on severity.

## Security & Memory-Safety Boundaries

1. **JNI Panic Containment**:
   An uncaught Rust panic across `extern "system"` JNI boundaries aborts the JVM executor process (`SIGABRT`). Every JNI entrypoint wraps execution in `std::panic::catch_unwind` and translates failures into `ar.com.craton.spark.jni.BoltNativeException`.
2. **Arrow C Data Interface Pointer Validation**:
   `FFI_ArrowArray` and `FFI_ArrowSchema` addresses passed from the JVM (`jlong`) are validated for non-null pointers and struct layout before dereferencing; ownership and `release` callbacks follow the Arrow C Data Interface contract strictly to prevent double-frees and leaks.
3. **PTX Disk Cache Directory**:
   Cached PTX modules loaded by the CUDA driver execute on the GPU. Operators should point `SPARK_LOCAL_DIRS` / `bolt_ptx_cache` at a private, non-world-writable directory owned by the executor user.
4. **Device Memory & Multi-Tenancy**:
   VRAM limits (`vramLimitBytes`) and task-scoped table cleanups bound per-executor GPU memory usage; in multi-tenant clusters, isolate executors in separate OS processes/containers because CUDA primary contexts are process-scoped.
