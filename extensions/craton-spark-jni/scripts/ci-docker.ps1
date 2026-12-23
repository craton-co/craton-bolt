# SPDX-License-Identifier: Apache-2.0
# Run local CI inside a Linux rust:1.85-bookworm Docker container before pushing to GitHub.
$ErrorActionPreference = "Stop"

$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$WorkspaceDir = (Resolve-Path (Join-Path $RepoDir "..")).Path

Write-Host "==> Running craton-spark-jni local CI in Docker (workspace: $WorkspaceDir)"

docker run --rm `
    -v "${WorkspaceDir}:/workspace" `
    -v "craton-cargo-registry:/usr/local/cargo/registry" `
    -v "craton-cargo-git:/usr/local/cargo/git" `
    -w "/workspace/craton-spark-jni" `
    -e "CARGO_TARGET_DIR=/tmp/craton-spark-jni-target" `
    rust:1.85-bookworm `
    bash -c "rustup component add rustfmt clippy >/dev/null 2>&1 || true; bash scripts/ci-local.sh"

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
