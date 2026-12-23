#!/usr/bin/env python3
"""In-process engine-vs-engine benchmark runner for DuckDB and Polars (CPU / GPU).

Loads the exact same Parquet files as `bolt_bench` into in-memory tables,
runs warm iterations, and emits comparable JSON + geometric mean summaries.
"""

import argparse
import json
import math
import statistics
import time


def parse_tables(specs):
    out = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        out[name] = paths.split(",")
    return out


def run_duckdb(tables, queries, iters, write_oracle=None):
    import duckdb

    con = duckdb.connect(":memory:")
    t0 = time.perf_counter()
    for name, paths in tables.items():
        if len(paths) == 1:
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{paths[0]}')")
        else:
            plist = ", ".join(f"'{p}'" for p in paths)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet([{plist}])")
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[duckdb] LOAD_MS={load_ms:.1f}")

    results = []
    oracle = {}
    for q in queries:
        name, sql = q["name"], q["sql"]
        try:
            t_cold0 = time.perf_counter()
            rows = con.execute(sql).fetchall()
            cold_ms = (time.perf_counter() - t_cold0) * 1000.0
            if write_oracle:
                oracle[name] = [[str(c) if c is not None else "NULL" for c in r] for r in rows]
            times = []
            for _ in range(iters):
                ts = time.perf_counter()
                con.execute(sql).fetchall()
                times.append((time.perf_counter() - ts) * 1000.0)
            med = statistics.median(times)
            mn = min(times)
            print(f"  [duckdb] {name:4s} cold={cold_ms:8.2f}ms med={med:8.2f}ms min={mn:8.2f}ms rows={len(rows)}")
            results.append({"name": name, "status": "ok", "cold_ms": cold_ms, "median_ms": med, "min_ms": mn, "rows": len(rows)})
        except Exception as e:
            print(f"  [duckdb] {name:4s} ERR: {e}")
            results.append({"name": name, "status": "error", "error": str(e)})

    if write_oracle:
        with open(write_oracle, "w", encoding="utf-8") as f:
            json.dump(oracle, f)
        print(f"[duckdb] Wrote oracle to {write_oracle}")
    return results


def run_polars(tables, queries, iters, gpu=False):
    import polars as pl

    engine_tag = "polars-gpu" if gpu else "polars"
    t0 = time.perf_counter()
    frames = {}
    for name, paths in tables.items():
        dfs = [pl.read_parquet(p) for p in paths]
        frames[name] = pl.concat(dfs) if len(dfs) > 1 else dfs[0]
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[{engine_tag}] LOAD_MS={load_ms:.1f}")

    ctx = pl.SQLContext(frames)
    collect_kw = {"engine": "gpu"} if gpu else {}
    results = []
    for q in queries:
        name, sql = q["name"], q["sql"]
        try:
            t_cold0 = time.perf_counter()
            df = ctx.execute(sql).collect(**collect_kw)
            cold_ms = (time.perf_counter() - t_cold0) * 1000.0
            times = []
            for _ in range(iters):
                ts = time.perf_counter()
                ctx.execute(sql).collect(**collect_kw)
                times.append((time.perf_counter() - ts) * 1000.0)
            med = statistics.median(times)
            mn = min(times)
            print(f"  [{engine_tag}] {name:4s} cold={cold_ms:8.2f}ms med={med:8.2f}ms min={mn:8.2f}ms rows={df.height}")
            results.append({"name": name, "status": "ok", "cold_ms": cold_ms, "median_ms": med, "min_ms": mn, "rows": df.height})
        except Exception as e:
            print(f"  [{engine_tag}] {name:4s} ERR: {e}")
            results.append({"name": name, "status": "error", "error": str(e)})
    return results


def geomean(results):
    ok = [max(r["median_ms"], 1e-4) for r in results if r["status"] == "ok"]
    if not ok:
        return float("nan"), 0
    return math.exp(sum(math.log(v) for v in ok) / len(ok)), len(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="duckdb,polars", help="Comma list: duckdb,polars,polars-gpu")
    ap.add_argument("--table", action="append", required=True, help="name=path1[,path2]")
    ap.add_argument("--queries", required=True, help="Path to queries JSON")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--write-oracle", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    tables = parse_tables(args.table)
    with open(args.queries, "r", encoding="utf-8") as f:
        queries = json.load(f)

    summary = {}
    for eng in [e.strip() for e in args.engine.split(",") if e.strip()]:
        if eng == "duckdb":
            res = run_duckdb(tables, queries, args.iters, args.write_oracle)
        elif eng == "polars":
            res = run_polars(tables, queries, args.iters, gpu=False)
        elif eng == "polars-gpu":
            res = run_polars(tables, queries, args.iters, gpu=True)
        else:
            raise ValueError(f"unknown engine: {eng}")
        gm, cnt = geomean(res)
        print(f"GEOMEAN [{eng}] ({cnt} queries): {gm:.2f} ms")
        summary[eng] = {"geomean_ms": gm, "passing": cnt, "queries": res}

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
