#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Pull an AMD run's results (logs, criterion estimates, manifests, REPORT.md)
# back to ./amd-results/<stamp>/.
#
#   scripts/amd/fetch.sh <user@host> <ssh-key> [<stamp>|latest]

set -euo pipefail
# Git Bash on Windows rewrites /-leading arguments into Windows paths; the
# remote paths here must reach ssh/scp untouched.
export MSYS_NO_PATHCONV=1
[ $# -ge 2 ] || { sed -n '4,8p' "$0"; exit 2; }
HOST="$1"; KEY="$2"; WHICH="${3:-latest}"
cd "$(dirname "$0")/../.."
SSH=(ssh -i "$KEY" -p "${PORT:-22}" -o StrictHostKeyChecking=accept-new)
if [ "$WHICH" = latest ]; then
    WHICH="$("${SSH[@]}" "$HOST" 'ls -1t ~/bolt-amd-results | head -1')"
fi
mkdir -p amd-results
"${SSH[@]}" "$HOST" "cd ~/bolt-amd-results && tar -czf - $WHICH" | tar -xzf - -C amd-results
echo "fetched amd-results/$WHICH"
[ -f "amd-results/$WHICH/REPORT.md" ] && sed -n '1,80p' "amd-results/$WHICH/REPORT.md"
