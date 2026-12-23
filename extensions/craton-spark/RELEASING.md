<!-- SPDX-License-Identifier: Apache-2.0 -->

# Releasing `craton-spark`

This document is for maintainers (see [`MAINTAINERS.md`](MAINTAINERS.md)) cutting a release of
`craton-spark-plugin_2.12`.

---

## 1. Pre-release Checklist

- [ ] Cut or pin the matching `craton-spark-jni` release (compiled against `craton-bolt` `0.16.0`).
- [ ] Verify all ScalaTest suites pass on both `cuda-stub` CI and a CUDA-capable GPU host (`mvn test`).
- [ ] Run `BoltBenchmarkSuite` (`-Dcraton.bench.rows=10000000`) on target GPU hardware and record any
      updated measurements in `docs/BENCHMARKS.md`.
- [ ] Confirm no open `critical` or `high` GitHub issues remain (or list them under *Known issues*).
- [ ] Update `<version>` and `<scm><tag>` in `pom.xml`.
- [ ] Promote `[Unreleased]` in `CHANGELOG.md` to `[X.Y.Z] - YYYY-MM-DD` and re-open `[Unreleased]`.
- [ ] Update *Supported Versions* in `SECURITY.md`.

## 2. Packaging the Fat Plugin JAR

On each supported target OS/architecture (`linux-x86_64`, `linux-aarch64`, `windows-x86_64`, `osx-aarch64`):

```bash
# Build native JNI library with CUDA enabled
cargo build --release --manifest-path ../craton-spark-jni/Cargo.toml

# Package shaded plugin JAR bundling arrow-c-data and NATIVE/<os-arch>/libcraton_spark_jni.*
mvn clean package -DskipTests
```

The shaded artifact is written to `target/craton-spark-plugin_2.12-X.Y.Z.jar`.

## 3. Checksums & Tagging

```bash
sha256sum target/craton-spark-plugin_2.12-X.Y.Z.jar > SHA256SUMS
gpg --armor --detach-sign SHA256SUMS

git tag -s vX.Y.Z -m "craton-spark vX.Y.Z"
git push origin vX.Y.Z
```

## 4. Licensing Reminder

`craton-spark` Scala/Java source is Apache-2.0, while shaded JARs bundling `libcraton_spark_jni`
link against `craton-bolt` (`AGPL-3.0-only`). Include [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)
with all distributed JARs.
