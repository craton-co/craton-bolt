<!-- SPDX-License-Identifier: Apache-2.0 -->

# Contributing to `craton-spark-jni`

Thank you for your interest in contributing to **craton-spark-jni**, developed and maintained by
[Craton Software Company](https://craton.com.ar).

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Development Setup

### Prerequisites

- **Rust Toolchain**: `1.85` or newer (Edition 2021; `rust-version = "1.85"` in `Cargo.toml`).
- **CUDA Toolkit** *(optional for CPU-only checks)*: CUDA Driver / Toolkit 12+ (`libcuda.so` / `nvcuda.dll`) for native GPU execution. Without a GPU or CUDA toolkit, build and test with `--no-default-features --features cuda-stub`.
- **Sibling `craton-bolt` checkout**: `Cargo.toml` resolves `craton-bolt` at `../bolt` (`version = "0.15.0"`).

### Build & Test Commands

```bash
# CPU-stub build and unit tests (no GPU or CUDA toolkit required)
cargo check --no-default-features --features cuda-stub
cargo test --no-default-features --features cuda-stub

# Native CUDA GPU build and tests (requires CUDA driver/toolkit)
cargo build --release
cargo test
```

---

## Coding Standards

1. **SPDX License Headers**:
   Every source file (`.rs`) should start with `// SPDX-License-Identifier: Apache-2.0`.
   Issue tracker pages start with `<!-- SPDX-License-Identifier: Apache-2.0 -->`.
2. **Formatting & Linting**:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --no-default-features --features cuda-stub --all-targets -- -D warnings
   ```
3. **FFI & `unsafe` Discipline**:
   - Every `unsafe` block (including Arrow FFI pointer imports/exports and CUDA driver calls) must carry a `// SAFETY:` comment stating the pointer, alignment, lifetime, and thread-safety invariants.
   - Every `extern "system"` JNI entrypoint must wrap its body in `std::panic::catch_unwind` and translate Rust panics and errors into `BoltNativeException` (never unwind across FFI).
   - Follow [`docs/FFI_SAFETY.md`](docs/FFI_SAFETY.md).
4. **CUDA Primary Context Sharing**:
   Always retain the process primary CUDA context (`cuDevicePrimaryCtxRetain`) rather than creating an isolated context (`cuCtxCreate`) so CratonVM (`--gpu` / `gpu4j`) and Bolt coexist on the same device.

---

## Issues, Governance & Releases

- Tracked issues and proposals live in GitHub Issues and [`ROADMAP.md`](ROADMAP.md).
- Maintainers and review process: [`MAINTAINERS.md`](MAINTAINERS.md), [`CODEOWNERS`](CODEOWNERS).
- Release procedure: [`RELEASING.md`](RELEASING.md).

## Developer Certificate of Origin (DCO)

All source contributions in this repository are submitted under the [Apache License, Version 2.0](LICENSE)
(note that compiled binaries link against upstream `craton-bolt`, which is `AGPL-3.0-only`; see [`NOTICE`](NOTICE)).
Sign off every commit with `git commit -s` to certify the [`DCO`](DCO):

```text
Signed-off-by: Your Name <your.email@example.com>
```
