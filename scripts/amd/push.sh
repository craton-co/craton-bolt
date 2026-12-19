#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Copy this source tree to an AMD GPU host and (optionally) start a run.
# Runs on the local machine (Linux, macOS, or Git Bash on Windows).
#
#   scripts/amd/push.sh <user@host> <ssh-key> [phases...]
#
# With no phases it only uploads. With phases it starts
# `scripts/amd/remote.sh <phases>` on the host inside a detached `nohup`
# (survives the ssh session) and prints how to follow it:
#
#   scripts/amd/push.sh ubuntu@10.0.0.5 ~/.ssh/amd.pem all
#   scripts/amd/push.sh ubuntu@10.0.0.5 ~/.ssh/amd.pem scale
#
# Environment:
#   REMOTE_DIR   destination directory on the host (default: ~/craton-bolt)
#   EXT_DIR=<duckdb-bolt-extension checkout>  also ship it (ext/), for the `ext` phase
#   OFFLINE=1    also ship target/amd-offline/{vendor,rust.tar.xz} (for hosts
#                without crates.io / static.rust-lang.org access; build it with
#                scripts/amd/make_offline_bundle.sh)
#   PORT         ssh port (default 22)

set -euo pipefail
# Git Bash on Windows rewrites /-leading arguments into Windows paths; the
# remote paths here must reach ssh/scp untouched.
export MSYS_NO_PATHCONV=1
[ $# -ge 2 ] || { sed -n '4,20p' "$0"; exit 2; }
HOST="$1"; KEY="$2"; shift 2
cd "$(dirname "$0")/../.."
REMOTE_DIR="${REMOTE_DIR:-craton-bolt}"
SSH=(ssh -i "$KEY" -p "${PORT:-22}" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
SCP=(scp -i "$KEY" -P "${PORT:-22}" -o StrictHostKeyChecking=accept-new)

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
TAR="$STAGE/bolt-src.tar.gz"

# The committed tree plus any uncommitted edits, without build output.
echo "packing $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty') ..."
git rev-parse HEAD > "$STAGE/COMMIT"
FILES="$STAGE/files.txt"
git ls-files -co --exclude-standard > "$FILES"
echo COMMIT >> "$FILES"
cp "$STAGE/COMMIT" ./COMMIT
tar --force-local -czf "$TAR" -T "$FILES"
rm -f ./COMMIT
if [ "${OFFLINE:-0}" = "1" ]; then
    [ -d target/amd-offline/vendor ] || { echo "run scripts/amd/make_offline_bundle.sh first" >&2; exit 1; }
    echo "packing offline bundle ..."
    tar --force-local -czf "$STAGE/offline.tar.gz" -C target/amd-offline vendor rust.tar.xz
fi
# The DuckDB extension checkout (EXT_DIR), unpacked next to the engine as ext/ for `remote.sh ext`.
if [ -n "${EXT_DIR:-}" ]; then
    echo "packing extension $EXT_DIR ..."
    ( cd "$EXT_DIR" && git ls-files -co --exclude-standard | grep -v '^\(target\|build\|venv\)/' \
        | while IFS= read -r f; do [ -e "$f" ] && echo "$f"; done > "$STAGE/ext_files.txt" \
      && tar --force-local -czf "$STAGE/ext.tar.gz" -T "$STAGE/ext_files.txt" )
fi
ls -la "$STAGE"

"${SSH[@]}" "$HOST" "mkdir -p $REMOTE_DIR"
"${SCP[@]}" "$TAR" "$HOST:$REMOTE_DIR/"
[ -f "$STAGE/offline.tar.gz" ] && "${SCP[@]}" "$STAGE/offline.tar.gz" "$HOST:$REMOTE_DIR/"
[ -f "$STAGE/ext.tar.gz" ] && "${SCP[@]}" "$STAGE/ext.tar.gz" "$HOST:$REMOTE_DIR/"
"${SSH[@]}" "$HOST" "cd $REMOTE_DIR && tar -xzf bolt-src.tar.gz && rm bolt-src.tar.gz && \
    if [ -f offline.tar.gz ]; then mkdir -p offline && tar -xzf offline.tar.gz && mv rust.tar.xz offline/ && rm offline.tar.gz; fi && \
    if [ -f ext.tar.gz ]; then rm -rf ext && mkdir ext && tar -xzf ext.tar.gz -C ext && rm ext.tar.gz; fi && \
    sed -i 's/\r\$//' scripts/amd/*.sh scripts/amd/*.py && chmod +x scripts/amd/*.sh && echo unpacked into \$(pwd)"

if [ $# -gt 0 ]; then
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    OUT="bolt-amd-results/$STAMP"
    "${SSH[@]}" "$HOST" "mkdir -p ~/$OUT && cd $REMOTE_DIR && \
        OUT=\$HOME/$OUT OFFLINE=${OFFLINE:-0} EXT_SCALES='${EXT_SCALES:-1e8 1e9}' BOLT_SCALES='${BOLT_SCALES:-1e8 1e9}' BENCH_SECS=${BENCH_SECS:-20} EXT_REPS=${EXT_REPS:-5} nohup scripts/amd/remote.sh $* > ~/$OUT/nohup.log 2>&1 < /dev/null & echo started pid \$!"
    echo
    echo "follow:  ${SSH[*]} $HOST 'tail -f ~/$OUT/run.log'"
    echo "fetch:   scripts/amd/fetch.sh $HOST $KEY $STAMP"
fi
