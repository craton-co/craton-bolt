#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run local CI inside a Linux rust:1.85-bookworm Docker container before pushing to GitHub.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_DIR="$(cd "${REPO_DIR}/.." && pwd)"

echo "==> Running craton-spark-jni local CI in Docker (workspace: ${WORKSPACE_DIR})"

docker run --rm \
    -v "${WORKSPACE_DIR}:/workspace" \
    -v "craton-cargo-registry:/usr/local/cargo/registry" \
    -v "craton-cargo-git:/usr/local/cargo/git" \
    -w "/workspace/craton-spark-jni" \
    -e "CARGO_TARGET_DIR=/tmp/craton-spark-jni-target" \
    rust:1.85-bookworm \
    bash -c "rustup component add rustfmt clippy >/dev/null 2>&1 || true; bash scripts/ci-local.sh"
