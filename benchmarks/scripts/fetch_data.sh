#!/usr/bin/env bash
set -euo pipefail

# Downloads ClickBench 5M Parquet (hits_0..4) and generates exact DuckDB oracles.
# Usage: bash benchmarks/scripts/fetch_data.sh [DATA_DIR]

DATA_DIR="${1:-./bench_data}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
QUERIES_DIR="$(cd "$SCRIPT_DIR/../queries" && pwd)"

mkdir -p "$DATA_DIR/clickbench/parts" "$DATA_DIR/ssb/sf10"

echo "=== ClickBench 5M (hits_0..4.parquet) ==="
for i in 0 1 2 3 4; do
    out="$DATA_DIR/clickbench/parts/hits_${i}.parquet"
    if [[ ! -f "$out" ]]; then
        echo "Downloading hits_${i}.parquet..."
        curl -fL "https://datasets.clickhouse.com/hits_compatible/athena_partitioned/hits_${i}.parquet" -o "$out"
    fi
done

if [[ ! -f "$DATA_DIR/clickbench/hits_5m.parquet" ]]; then
    echo "Merging 5M-row ClickBench Parquet..."
    python3 - "$DATA_DIR/clickbench" << 'PY'
import sys, duckdb
base = sys.argv[1]
con = duckdb.connect()
con.execute(f"""
    COPY (
        SELECT * FROM read_parquet('{base}/parts/hits_*.parquet') LIMIT 5000000
    ) TO '{base}/hits_5m.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)
""")
PY
fi

if [[ ! -f "$DATA_DIR/clickbench/cb_5m_oracle.json" ]]; then
    echo "Generating DuckDB ClickBench 5M oracle..."
    python3 "$SCRIPT_DIR/bench_engines.py" \
        --engine duckdb \
        --table "hits=$DATA_DIR/clickbench/hits_5m.parquet" \
        --queries "$QUERIES_DIR/clickbench.json" \
        --iters 1 \
        --write-oracle "$DATA_DIR/clickbench/cb_5m_oracle.json"
fi

echo "Data ready in $DATA_DIR"
