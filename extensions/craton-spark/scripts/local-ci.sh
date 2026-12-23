#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs the full GitHub CI pipeline (craton-spark-jni cuda-stub + mvn test + jacoco + package)
# inside a clean Ubuntu 24.04 Docker container before pushing to GitHub.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPARK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${SPARK_DIR}/.." && pwd)"
JNI_DIR="${WORKSPACE_ROOT}/craton-spark-jni"
BOLT_DIR="${WORKSPACE_ROOT}/bolt"

REBUILD_IMAGE=false
WITH_BENCH=false
for arg in "$@"; do
  case "$arg" in
    --rebuild-image) REBUILD_IMAGE=true ;;
    --with-bench) WITH_BENCH=true ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

[[ -d "$JNI_DIR" ]] || { echo "Sibling craton-spark-jni not found at $JNI_DIR" >&2; exit 1; }
[[ -d "$BOLT_DIR" ]] || { echo "Sibling bolt not found at $BOLT_DIR" >&2; exit 1; }

IMAGE_TAG="craton-spark-ci:ubuntu24"
if [[ "$REBUILD_IMAGE" == "true" ]] || [[ -z "$(docker images -q "$IMAGE_TAG")" ]]; then
  echo "==> Building Docker CI image ${IMAGE_TAG}..."
  docker build -f "${SPARK_DIR}/docker/Dockerfile.ci" -t "$IMAGE_TAG" "$SPARK_DIR"
fi

MVN_CMD="mvn -B -Pcuda-stub test"
if [[ "$WITH_BENCH" == "true" ]]; then
  MVN_CMD="mvn -B -Pbench test"
fi

echo "==> Running local CI in Docker (${IMAGE_TAG})..."
docker run --rm \
  -v "${SPARK_DIR}:/src/craton-spark:ro" \
  -v "${JNI_DIR}:/src/craton-spark-jni:ro" \
  -v "${BOLT_DIR}:/src/bolt:ro" \
  -v "craton-ci-m2:/root/.m2/repository" \
  -v "craton-ci-cargo:/usr/local/cargo/registry" \
  "$IMAGE_TAG" \
  bash /src/craton-spark/scripts/ci-in-container.sh "$MVN_CMD"

echo "==> Local Docker CI PASSED."
