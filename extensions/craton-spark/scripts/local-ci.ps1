# SPDX-License-Identifier: Apache-2.0
# Runs the full GitHub CI pipeline (craton-spark-jni cuda-stub + mvn test + jacoco + package)
# inside a clean Ubuntu 24.04 Docker container before pushing to GitHub.
param(
    [switch]$RebuildImage,
    [switch]$WithBench
)

$ErrorActionPreference = "Stop"

$SparkDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$WorkspaceRoot = (Resolve-Path (Join-Path $SparkDir "..")).Path
$JniDir = Join-Path $WorkspaceRoot "craton-spark-jni"
$BoltDir = Join-Path $WorkspaceRoot "bolt"

if (-not (Test-Path $JniDir)) {
    throw "Sibling craton-spark-jni directory not found at $JniDir"
}
if (-not (Test-Path $BoltDir)) {
    throw "Sibling bolt directory not found at $BoltDir"
}

$ImageTag = "craton-spark-ci:ubuntu24"
$Existing = docker images -q $ImageTag
if ($RebuildImage -or -not $Existing) {
    Write-Host "==> Building Docker CI image $ImageTag..." -ForegroundColor Cyan
    docker build -f (Join-Path $SparkDir "docker\Dockerfile.ci") -t $ImageTag $SparkDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$MvnCmd = if ($WithBench) { "mvn -B -Pbench test" } else { "mvn -B -Pcuda-stub test" }

Write-Host "==> Running local CI in Docker ($ImageTag)..." -ForegroundColor Cyan
docker run --rm `
    -v "${SparkDir}:/src/craton-spark:ro" `
    -v "${JniDir}:/src/craton-spark-jni:ro" `
    -v "${BoltDir}:/src/bolt:ro" `
    -v "craton-ci-m2:/root/.m2/repository" `
    -v "craton-ci-cargo:/usr/local/cargo/registry" `
    $ImageTag `
    bash /src/craton-spark/scripts/ci-in-container.sh $MvnCmd

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "==> Local Docker CI PASSED." -ForegroundColor Green
