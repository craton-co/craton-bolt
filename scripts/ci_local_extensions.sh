#!/usr/bin/env bash
set -euo pipefail

# Local Docker CI for all Bolt monorepo extensions (one parallel container per extension):
#   1. extensions/pg-bolt          (Rust cuda-stub fmt + clippy + unit tests)
#   2. extensions/duckdb-bolt      (Rust cuda-stub fmt + clippy + core unit tests)
#   3. extensions/craton-spark-jni (Rust cuda-stub fmt + clippy + unit tests)
#   4. extensions/craton-spark     (Maven Scala/Java test compile & unit tests)

cd "$(dirname "$0")/.."

echo "========================================"
echo " Preparing Extension CI Docker Images..."
echo "========================================"

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

cat << 'EOF' > "$TMP_DIR/Dockerfile.ext-rust"
FROM rust:latest
WORKDIR /workspace
RUN rustup component add rustfmt clippy
EOF

cat << 'EOF' > "$TMP_DIR/Dockerfile.ext-spark"
FROM maven:3.9-eclipse-temurin-17
WORKDIR /workspace
EOF

docker build -t local-ci-ext-rust -f "$TMP_DIR/Dockerfile.ext-rust" "$TMP_DIR" &
RUST_IMG_PID=$!
docker build -t local-ci-ext-spark -f "$TMP_DIR/Dockerfile.ext-spark" "$TMP_DIR" &
SPARK_IMG_PID=$!

RUST_IMG_EXIT=0; SPARK_IMG_EXIT=0
wait $RUST_IMG_PID || RUST_IMG_EXIT=$?
wait $SPARK_IMG_PID || SPARK_IMG_EXIT=$?

if [[ $RUST_IMG_EXIT -ne 0 || $SPARK_IMG_EXIT -ne 0 ]]; then
    echo "ERROR: Docker image build failed (rust=$RUST_IMG_EXIT, spark=$SPARK_IMG_EXIT)."
    exit 1
fi

if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
    HOST_DIR="$(pwd -W)"
    HOST_TMP_DIR="$(cd "$TMP_DIR" && pwd -W)"
    export MSYS_NO_PATHCONV=1
else
    HOST_DIR="$PWD"
    HOST_TMP_DIR="$TMP_DIR"
fi

CACHE_COMMON=(
    -v "$HOST_DIR:/workspace"
    -v "local-ci-cargo-registry:/usr/local/cargo/registry"
)

echo ""
echo "========================================"
echo " Running 4 Extension Containers in Parallel..."
echo "========================================"
echo "(output is prefixed: [PG-BOLT], [DUCKDB-BOLT], [SPARK-JNI], [SPARK-JVM])"
echo ""

# 1. pg-bolt
(
    set +e
    docker run --rm --cpus 2 \
        "${CACHE_COMMON[@]}" \
        -v "local-ci-target-pg-bolt:/target" \
        -v "$HOST_TMP_DIR:/ci_tmp" \
        -e CARGO_TARGET_DIR=/target \
        -e CARGO_INCREMENTAL=0 \
        local-ci-ext-rust bash -c "
  set -ex
  cd /workspace/extensions/pg-bolt
  cargo fmt --all -- --check
  cargo clippy --lib --tests --no-default-features --features cuda-stub -- -D warnings
  cargo test --lib --no-default-features --features cuda-stub
" 2>&1 | sed 's/^/[PG-BOLT] /'
    echo "${PIPESTATUS[0]}" > "$TMP_DIR/pg_bolt.exit"
) &
PG_PID=$!

# 2. duckdb-bolt
(
    set +e
    docker run --rm --cpus 2 \
        "${CACHE_COMMON[@]}" \
        -v "local-ci-target-duckdb-bolt:/target" \
        -v "$HOST_TMP_DIR:/ci_tmp" \
        -e CARGO_TARGET_DIR=/target \
        -e CARGO_INCREMENTAL=0 \
        local-ci-ext-rust bash -c "
  set -ex
  cd /workspace/extensions/duckdb-bolt
  cargo fmt --all -- --check
  cargo clippy -p duckdb-bolt-core --lib --no-default-features --features cuda-stub -- -D warnings
  cargo test -p duckdb-bolt-core --lib --no-default-features --features cuda-stub
" 2>&1 | sed 's/^/[DUCKDB-BOLT] /'
    echo "${PIPESTATUS[0]}" > "$TMP_DIR/duckdb_bolt.exit"
) &
DUCKDB_PID=$!

# 3. craton-spark-jni
(
    set +e
    docker run --rm --cpus 2 \
        "${CACHE_COMMON[@]}" \
        -v "local-ci-target-spark-jni:/target" \
        -v "$HOST_TMP_DIR:/ci_tmp" \
        -e CARGO_TARGET_DIR=/target \
        -e CARGO_INCREMENTAL=0 \
        local-ci-ext-rust bash -c "
  set -ex
  cd /workspace/extensions/craton-spark-jni
  cargo fmt --all -- --check
  cargo clippy --lib --tests --no-default-features --features cuda-stub -- -D warnings
  cargo test --lib --tests --no-default-features --features cuda-stub
" 2>&1 | sed 's/^/[SPARK-JNI] /'
    echo "${PIPESTATUS[0]}" > "$TMP_DIR/spark_jni.exit"
) &
JNI_PID=$!

# 4. craton-spark (JVM / Scala / Maven)
(
    set +e
    docker run --rm --cpus 2 \
        -v "$HOST_DIR:/workspace" \
        -v "local-ci-m2-repo:/root/.m2" \
        -v "$HOST_TMP_DIR:/ci_tmp" \
        local-ci-ext-spark bash -c "
  set -ex
  cd /workspace/extensions/craton-spark
  mvn -B test-compile
" 2>&1 | sed 's/^/[SPARK-JVM] /'
    echo "${PIPESTATUS[0]}" > "$TMP_DIR/spark_jvm.exit"
) &
JVM_PID=$!

wait $PG_PID
wait $DUCKDB_PID
wait $JNI_PID
wait $JVM_PID

PG_EXIT=$(cat "$TMP_DIR/pg_bolt.exit" 2>/dev/null || echo 1)
DUCKDB_EXIT=$(cat "$TMP_DIR/duckdb_bolt.exit" 2>/dev/null || echo 1)
JNI_EXIT=$(cat "$TMP_DIR/spark_jni.exit" 2>/dev/null || echo 1)
JVM_EXIT=$(cat "$TMP_DIR/spark_jvm.exit" 2>/dev/null || echo 1)

echo ""
echo "========================================"
echo " Extension CI Results"
echo "========================================"
printf " PG-BOLT:     %s\n" "$([[ $PG_EXIT -eq 0 ]] && echo PASSED || echo "FAILED (exit $PG_EXIT)")"
printf " DUCKDB-BOLT: %s\n" "$([[ $DUCKDB_EXIT -eq 0 ]] && echo PASSED || echo "FAILED (exit $DUCKDB_EXIT)")"
printf " SPARK-JNI:   %s\n" "$([[ $JNI_EXIT -eq 0 ]] && echo PASSED || echo "FAILED (exit $JNI_EXIT)")"
printf " SPARK-JVM:   %s\n" "$([[ $JVM_EXIT -eq 0 ]] && echo PASSED || echo "FAILED (exit $JVM_EXIT)")"

if [[ $PG_EXIT -ne 0 || $DUCKDB_EXIT -ne 0 || $JNI_EXIT -ne 0 || $JVM_EXIT -ne 0 ]]; then
    echo ""
    echo " EXTENSION LOCAL CI FAILED."
    exit 1
fi

echo ""
echo "========================================"
echo " EXTENSION LOCAL CI COMPLETED SUCCESSFULLY!"
echo "========================================"
