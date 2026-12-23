---
name: Bug report
about: Report a bug or wrong query result in craton-spark
title: "[BUG] "
labels: bug
---

## Environment
- `craton-spark` version:
- `craton-spark-jni` / `craton-bolt` version (`BoltJniBridge.ping()`):
- Apache Spark / Scala version:
- JDK / CratonVM version:
- OS & CUDA driver version:

## Description
A clear description of the bug (wrong result, crash, memory leak, or unexpected CPU fallback).

## Reproduction
Minimal DataFrame / SQL reproduction, `spark.craton.bolt.*` settings, and `.explain("formatted")` output.

## Expected vs Actual Behavior
Expected Spark CPU result vs actual Bolt result (or stack trace).
