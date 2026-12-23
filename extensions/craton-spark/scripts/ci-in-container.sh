#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Runs inside the craton-spark-ci Docker container with /src/{craton-spark,craton-spark-jni,bolt} mounted read-only.
set -euo pipefail

MVN_CMD="${1:-mvn -B -Pcuda-stub test}"

rm -rf /tmp/ci-work
mkdir -p /tmp/ci-work/craton-spark /tmp/ci-work/craton-spark-jni /tmp/ci-work/bolt
tar -C /src/craton-spark --exclude=target --exclude=.git --exclude=.idea -cf - . | tar -C /tmp/ci-work/craton-spark -xf -
tar -C /src/craton-spark-jni --exclude=target --exclude=.git -cf - . | tar -C /tmp/ci-work/craton-spark-jni -xf -
tar -C /src/bolt --exclude=target --exclude=.git -cf - . | tar -C /tmp/ci-work/bolt -xf -

echo "==> Building craton-spark-jni (cuda-stub)..."
cd /tmp/ci-work/craton-spark-jni
cargo build --release --no-default-features --features cuda-stub

echo "==> Running craton-spark tests..."
cd /tmp/ci-work/craton-spark
${MVN_CMD}

echo "==> Packaging shaded plugin JAR..."
mvn -B package -DskipTests
ls -lh target/craton-spark-plugin_2.12-*.jar
