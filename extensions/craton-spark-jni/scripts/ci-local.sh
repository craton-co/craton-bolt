#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Local CI checks executed inside Docker (Linux x86_64, rust:1.85-bookworm).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/craton-spark-jni-target}"

echo "==> [1/4] Checking formatting (cargo fmt)"
cargo fmt --all -- --check

echo "==> [2/4] Running Clippy (cuda-stub, -D warnings)"
cargo clippy --no-default-features --features cuda-stub --all-targets -- -D warnings

echo "==> [3/4] Running unit & integration tests (cuda-stub)"
cargo test --no-default-features --features cuda-stub

echo "==> [4/4] Checking licenses & advisories (cargo deny)"
if command -v cargo-deny >/dev/null 2>&1; then
    cargo deny check
else
    echo "cargo-deny not installed; skipping (install with: cargo install cargo-deny --locked)"
fi

echo "==> Local CI passed."
