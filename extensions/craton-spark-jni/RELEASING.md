<!-- SPDX-License-Identifier: Apache-2.0 -->

# Releasing `craton-spark-jni`

This document is for maintainers (see [`MAINTAINERS.md`](MAINTAINERS.md)) cutting a release of
`craton-spark-jni` alongside the companion [`craton-spark`](https://github.com/craton-co/craton-spark) plugin.

---

## 1. Pre-release Checklist

- [ ] Verify all CI checks pass on `main` (`cargo fmt`, `cargo clippy --no-default-features --features cuda-stub`, `cargo test --no-default-features --features cuda-stub`).
- [ ] Run the full GPU test suite (`cargo test`) and Spark integration suites in `craton-spark` on a CUDA-capable host.
- [ ] Confirm no open `critical` or `high` GitHub issues remain (or document them under *Known issues*).
- [ ] Update `version` in `Cargo.toml` and verify the `craton-bolt` version pin matches the target release.
- [ ] Update `CHANGELOG.md`: promote `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD` and re-open `[Unreleased]`.
- [ ] Update the *Supported Versions* table in `SECURITY.md`.
- [ ] Confirm `BoltJniBridge.ping()` version string matches the pinned `craton-bolt` release (`craton-bolt-0.15.0-ready`).

## 2. Building Native Artifacts

Build release shared libraries for each supported platform on a CUDA 12+ host:

```bash
# Linux x86_64 (CUDA enabled)
cargo build --release --locked
# -> target/release/libcraton_spark_jni.so

# Windows x86_64 (CUDA enabled)
cargo build --release --locked
# -> target/release/craton_spark_jni.dll
```

CPU-only stub builds (`--no-default-features --features cuda-stub`) are for CI verification and development without a GPU; label any stub artifact explicitly so it is never confused with a CUDA-enabled release binary.

## 3. Checksums & Tagging

```bash
sha256sum libcraton_spark_jni.so > SHA256SUMS
gpg --armor --detach-sign SHA256SUMS

git tag -s vX.Y.Z -m "craton-spark-jni vX.Y.Z"
git push origin vX.Y.Z
```

## 4. Licensing Reminder

`craton-spark-jni` source code is licensed under Apache-2.0, while compiled `libcraton_spark_jni` binaries link against `craton-bolt` (`AGPL-3.0-only`). Ensure both [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) accompany all binary distributions.
