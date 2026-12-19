#!/usr/bin/env bash
# Append DuckDB's extension footer to a built cdylib so `LOAD` accepts it.
#   pack_ext.sh <extension-repo> <raw lib: bolt.dll | libbolt.so> <out .duckdb_extension> [platform]
# platform defaults to linux_amd64 / windows_amd64 from the lib suffix. DuckDB must be exactly v2.0.0
# (the extension uses the unstable C API).
set -euo pipefail
repo=$1; lib=$2; out=$3
plat=${4:-}
if [ -z "$plat" ]; then case "$lib" in *.dll) plat=windows_amd64;; *) plat=linux_amd64;; esac; fi
py=${PYTHON:-python3}; command -v "$py" >/dev/null || py=python
"$py" "$repo/extension-ci-tools/scripts/append_extension_metadata.py" \
  -l "$lib" -o "$out" -n bolt -dv v2.0.0 -ev "${EXT_VERSION:-v0.1.0}" -p "$plat" --abi-type C_STRUCT_UNSTABLE
ls -la "$out"
