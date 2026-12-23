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

1. **GitHub Private Vulnerability Reporting**: Open a private advisory in the `craton-spark` repository.
2. **Email**: Contact **`security@craton.com.ar`** with subject `[SECURITY] craton-spark: <brief summary>`.

Please include:
- Description and impact (wrong query results, JVM/executor crash, off-heap memory leak, or arbitrary code/file access).
- Minimal Spark SQL / DataFrame reproduction and `.explain("formatted")` output.
- Versions of `craton-spark`, `craton-spark-jni`, `craton-bolt`, Spark, JDK/CratonVM, OS, and CUDA driver.

### Response Timeline

- **Acknowledgement**: Within **48 hours** of receipt.
- **Initial Assessment & Triage**: Within **5 business days**.
- **Remediation & Coordinated Disclosure**: Within **30–90 days** depending on severity.

## Security Considerations

1. **Native Library Extraction (`NativeLoader`)**:
   `NativeLoader` extracts `libcraton_spark_jni` from `NATIVE/<os-arch>/` inside the plugin JAR
   into a temporary directory before calling `System.load`. Ensure executor temp directories are
   private to the Spark executor user.
2. **PTX Disk Cache (`SPARK_LOCAL_DIRS`)**:
   Compiled PTX modules cached under `SPARK_LOCAL_DIRS` are loaded into the CUDA driver; keep
   `SPARK_LOCAL_DIRS` non-world-writable.
3. **JNI & Arrow Off-Heap Safety**:
   `BoltBatchIterator` registers a `TaskContext` completion listener to release Arrow
   `BufferAllocator` allocations and native broadcast registrations on task failure or cancellation.
