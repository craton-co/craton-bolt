#!/usr/bin/env bash
set -euo pipefail

# Autopromote Bolt extension versions when the core `craton-bolt` engine updates.
#
# Reads `craton-bolt` version from root `Cargo.toml` and updates:
#   - extensions/pg-bolt/{Cargo.toml, pg_bolt.control, META.json}
#   - extensions/duckdb-bolt/Cargo.toml
#   - extensions/craton-spark-jni/Cargo.toml
#   - extensions/craton-spark/pom.xml
#
# Idempotent: if an extension already pins the current `craton-bolt` version,
# its version is left untouched.
#
# Usage: bash scripts/promote_extensions.sh [--bump auto|patch|minor] [--dry-run]

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUMP_MODE="auto"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bump) BUMP_MODE="${2:?missing value for --bump}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$BUMP_MODE" in
    auto|patch|minor) ;;
    *) echo "Unsupported --bump mode: $BUMP_MODE (expected auto|patch|minor)" >&2; exit 2 ;;
esac

read_pkg_version() {
    awk -F'"' '/^version[[:space:]]*=/ { print $2; exit }' "$1"
}

read_bolt_dep_version() {
    sed -nE 's/.*craton-bolt[[:space:]]*=[[:space:]]*\{[^}]*version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$1" | head -n 1
}

bump_semver() {
    local cur="$1" mode="$2" old_eng="$3" new_eng="$4"
    local maj min pat omaj omin _ nmaj nmin _2
    IFS=. read -r maj min pat <<< "$cur"
    if [[ "$mode" == "auto" ]]; then
        IFS=. read -r omaj omin _ <<< "$old_eng"
        IFS=. read -r nmaj nmin _2 <<< "$new_eng"
        if (( nmaj > omaj || (nmaj == omaj && nmin > omin) )); then
            mode="minor"
        else
            mode="patch"
        fi
    fi
    if [[ "$mode" == "minor" ]]; then
        echo "${maj}.$((min + 1)).0"
    else
        echo "${maj}.${min}.$((pat + 1))"
    fi
}

sed_inplace() {
    local expr="$1" file="$2"
    local tmp="${file}.tmp.$$"
    sed -E "$expr" "$file" > "$tmp"
    mv "$tmp" "$file"
}

ENGINE_VER="$(read_pkg_version "$ROOT/Cargo.toml")"
if [[ -z "$ENGINE_VER" ]]; then
    echo "ERROR: could not read [package] version from $ROOT/Cargo.toml" >&2
    exit 1
fi
echo "Engine craton-bolt version: $ENGINE_VER"
CHANGED_ANY=0

promote_cargo_ext() {
    local name="$1" cargo_file="$2" is_duckdb="${3:-0}"
    local old_eng old_ver new_ver
    old_eng="$(read_bolt_dep_version "$cargo_file")"
    if [[ -z "$old_eng" ]]; then
        echo "ERROR: could not find craton-bolt version pin in $cargo_file" >&2
        exit 1
    fi
    if [[ "$old_eng" == "$ENGINE_VER" ]]; then
        echo "  $name: already at craton-bolt $ENGINE_VER"
        PROMOTED_VER=""
        return 1
    fi
    old_ver="$(read_pkg_version "$cargo_file")"
    new_ver="$(bump_semver "$old_ver" "$BUMP_MODE" "$old_eng" "$ENGINE_VER")"
    echo "  $name: $old_ver -> $new_ver (craton-bolt $ENGINE_VER)"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        sed_inplace "0,/^version[[:space:]]*=[[:space:]]*\"[^\"]+\"/s//version = \"${new_ver}\"/" "$cargo_file"
        sed_inplace "s/(craton-bolt[[:space:]]*=[[:space:]]*\{[^}]*version[[:space:]]*=[[:space:]]*\")[^\"]+(\")/\1${ENGINE_VER}\2/" "$cargo_file"
        if [[ "$is_duckdb" -eq 1 ]]; then
            sed_inplace "s/(duckdb_bolt_core[[:space:]]*=[[:space:]]*\{[^}]*version[[:space:]]*=[[:space:]]*\")[^\"]+(\")/\1${new_ver}\2/" "$cargo_file"
        fi
    fi
    CHANGED_ANY=1
    PROMOTED_VER="$new_ver"
    return 0
}

# 1. pg-bolt
if promote_cargo_ext "pg-bolt" "$ROOT/extensions/pg-bolt/Cargo.toml" 0; then
    if [[ "$DRY_RUN" -eq 0 ]]; then
        [[ -f "$ROOT/extensions/pg-bolt/pg_bolt.control" ]] && \
            sed_inplace "s/(default_version[[:space:]]*=[[:space:]]*')[^']+(')/\1${PROMOTED_VER}\2/" "$ROOT/extensions/pg-bolt/pg_bolt.control"
        [[ -f "$ROOT/extensions/pg-bolt/META.json" ]] && \
            sed_inplace "0,/\"version\"[[:space:]]*:[[:space:]]*\"[^\"]+\"/s//\"version\": \"${PROMOTED_VER}\"/" "$ROOT/extensions/pg-bolt/META.json"
    fi
fi

# 2. duckdb-bolt
promote_cargo_ext "duckdb-bolt" "$ROOT/extensions/duckdb-bolt/Cargo.toml" 1 || true

# 3. craton-spark-jni (+ keep craton-spark pom.xml in sync)
if promote_cargo_ext "craton-spark-jni" "$ROOT/extensions/craton-spark-jni/Cargo.toml" 0; then
    if [[ "$DRY_RUN" -eq 0 && -f "$ROOT/extensions/craton-spark/pom.xml" ]]; then
        sed_inplace "0,/<version>[^<]+<\/version>/s//<version>${PROMOTED_VER}<\/version>/" "$ROOT/extensions/craton-spark/pom.xml"
        sed_inplace "s/<tag>v[^<]+<\/tag>/<tag>v${PROMOTED_VER}<\/tag>/" "$ROOT/extensions/craton-spark/pom.xml"
    fi
fi

if [[ "$CHANGED_ANY" -eq 0 ]]; then
    echo "No extension promotions needed."
fi
