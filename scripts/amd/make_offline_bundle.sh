#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Prepare target/amd-offline/ for an AMD host without internet access:
#   vendor/        every crate the hip + reference-benches builds need
#   rust.tar.xz    a standalone x86_64 Linux Rust toolchain (the MSRV-compatible
#                  stable this tree is tested with)
# Then: OFFLINE=1 scripts/amd/push.sh <host> <key> all

set -euo pipefail
cd "$(dirname "$0")/../.."
RUST_VERSION="${RUST_VERSION:-1.97.1}"
DEST=target/amd-offline
mkdir -p "$DEST"
cargo vendor --versioned-dirs --locked "$DEST/vendor" > "$DEST/vendor-config.toml"
if [ ! -f "$DEST/rust.tar.xz" ]; then
    curl -fL -o "$DEST/rust.tar.xz" \
        "https://static.rust-lang.org/dist/rust-${RUST_VERSION}-x86_64-unknown-linux-gnu.tar.xz"
fi
du -sh "$DEST"/*
