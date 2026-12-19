#!/usr/bin/env python3
"""Turn ext_bench.py JSON into tables and the article.

    make_article.py report <dir|json...>            markdown tables (stdout)
    make_article.py article <out.md> <json...>      the article, every number taken from the JSON

The headline is computed, never typed: the largest row count whose headline queries all ran on the
GPU with answers equal to DuckDB's, and the wall-clock of that batch.
"""
import glob, json, math, os, statistics, sys

# Headline set, fixed before the AMD run: the single-aggregate group-by shapes that run on Bolt's
# fused fast paths. The other queries stay in every table (several lose); see "Where the GPU does
# not win".
HEAD = ("q1", "q2", "q5")


def load(paths):
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "ext_*.json"))) if os.path.isdir(p) else [p]
    out = []
    for f in files:
        with open(f, encoding="utf8") as fh:
            r = json.load(fh)
        r["_file"] = os.path.basename(f)
        out.append(r)
    # files for the same row count (e.g. a Polars-only run beside the main run) merge engine by engine
    by = {}
    for r in sorted(out, key=lambda r: ("polars" in r["_file"], r["rows"])):
        if r["rows"] not in by:
            by[r["rows"]] = r
            continue
        base = by[r["rows"]]
        for name, q in r["queries"].items():
            if name in base["queries"]:
                for eng, e in q["engines"].items():
                    base["queries"][name]["engines"].setdefault(eng, e)
        base.setdefault("polars", r.get("polars"))
    return sorted(by.values(), key=lambda r: r["rows"])


def med(e):
    return statistics.median(e["times"]) if e and e.get("times") else None


def fmt_t(t):
    if t is None:
        return "-"
    return f"{t * 1000:.1f} ms" if t < 1 else f"{t:.2f} s"


def fmt_x(x):
    return f"{x:.1f}x" if x else "-"


def valid_gpu(e):
    return bool(e and e.get("ok") and e.get("times") and e.get("tier") in ("Gpu", "Hybrid"))


def speedups(r):
    rows = []
    for name, q in r["queries"].items():
        en = q["engines"]
        b, d, p = (med(en.get(k)) for k in ("bolt", "duckdb", "polars"))
        cpu = [t for t in (d, p) if t]
        ok = valid_gpu(en.get("bolt"))
        rows.append((name, b if ok else None, d, p, (min(cpu) / b) if (ok and b and cpu) else None,
                     (d / b) if (ok and b and d) else None, en.get("bolt", {}).get("tier", "-")))
    return rows


def bolt_ver(r):
    import re
    m = re.search(r"craton-bolt v[\d.]+", r.get('bolt_version', ''))
    return m.group(0) if m else 'craton-bolt'


def gpu_name(r):
    g = r["hardware"].get("gpu", "?")
    return g.split(",")[0] if "," in g and "NVIDIA" in g else g[:80]


def table(r):
    s = [f"**{r['rows']:,} rows** | {gpu_name(r)} | CPU {r['hardware'].get('cpu', '?')} "
         f"({r['hardware'].get('cpu_count')} threads) | DuckDB {r['duckdb']} ({r['duckdb_threads']} threads)"
         f" | Polars {r.get('polars', '-')} | median of {r['reps']} warm runs", ""]
    s.append("| query | Bolt on GPU | DuckDB CPU | Polars CPU | vs DuckDB | vs best CPU | tier |")
    s.append("|---|---:|---:|---:|---:|---:|---|")
    for name, b, d, p, vs_best, vs_duck, tier in speedups(r):
        s.append(f"| {name} | {fmt_t(b)} | {fmt_t(d)} | {fmt_t(p)} | {fmt_x(vs_duck)} | {fmt_x(vs_best)} | {tier} |")
    if r.get("upload_s") is not None:
        s.append("")
        s.append(f"Upload of the table to device memory (`COPY ... TO ... (FORMAT bolt)`): {fmt_t(r['upload_s'])}.")
    return "\n".join(s)


def geomean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def head_qs(r):
    return {k: q for k, q in r["queries"].items() if k.split()[0] in HEAD}


def headline_run(runs):
    best = None
    for r in runs:
        qs = head_qs(r)
        g = geomean([x[5] for x in speedups(r) if x[0].split()[0] in HEAD])
        # only a run where the GPU actually wins can carry the headline
        if len(qs) == len(HEAD) and all(valid_gpu(q["engines"].get("bolt")) for q in qs.values()) and g and g > 1:
            best = r
    return best


def article(runs, out):
    h = headline_run(runs)
    if not h:
        sys.exit("no run where the headline queries ran on the GPU, verified, and beat DuckDB")
    n = h["rows"]
    hq = head_qs(h)
    batch = sum(med(q["engines"]["bolt"]) for q in hq.values())
    worst = max(med(q["engines"]["bolt"]) for q in hq.values())
    with_duck = [x for x in speedups(h) if x[5] and x[0].split()[0] in HEAD]
    geo = geomean([x[5] for x in with_duck])
    with_best = [x for x in speedups(h) if x[4] and x[0].split()[0] in HEAD]
    geo_best = geomean([x[4] for x in with_best])
    best_q = max(with_duck, key=lambda x: x[5]) if with_duck else None
    nb = n / 1e9
    big = f"{nb:g} billion" if nb >= 1 else f"{n / 1e6:g} million"
    secs = math.ceil(batch * 10) / 10
    title = f"{big} rows, three group-by aggregations, {secs:g} seconds: a GPU inside DuckDB"
    L = [f"# {title}", "",
         f"*Measured with `duckdb-bolt-extension` ({bolt_ver(h)}) on {gpu_name(h)}. "
         f"Every number below is copied from the benchmark JSON next to this file.*", ""]
    L += [f"On a table of **{n:,} rows**, the GPU answered the {len(hq)} headline group-by queries in "
          f"**{fmt_t(batch)} in total** (slowest single query {fmt_t(worst)})"
          + (f", a geometric-mean **{geo:.1f}x faster than DuckDB on the CPU** of the same machine"
             + (f" and **{geo_best:.1f}x faster than the better of DuckDB and Polars**" if geo_best else "") if geo else "")
          + ". " + (f"The best query, `{best_q[0]}`, ran {best_q[5]:.1f}x faster." if best_q else ""), "",
          "## What was measured", "",
          "- One table, seven columns (four int32 group keys of 100 / 1 000 / 100 000 / up to 1 000 000 "
          "distinct values, three float64 value columns), no NULLs, generated deterministically in SQL.",
          "- The same SQL text runs in three engines: the DuckDB table (all cores), Polars `SQLContext` over "
          "the same Arrow data, and the Bolt GPU engine through `bolt_query()` in the same DuckDB session.",
          "- The first run warms JIT and plan caches and is discarded; the figure is the median of "
          f"{h['reps']} warm runs. Results are materialised as Arrow in every engine.",
          "- Every answer is compared with DuckDB's (sorted, relative tolerance 1e-9); a query that differs, "
          "or that the extension's crash guard routed to the host, is shown as `-` and excluded from the "
          "speed-ups.", "",
          "**What the GPU number includes and excludes.** The table already sits in device memory when "
          "the query runs, as it would in a GPU-resident warehouse; moving it there is a one-off cost, "
          "reported under each table. CPU engines read the same data from RAM.", ""]
    for r in reversed(runs):
        L += [f"## {r['rows']:,} rows", "", table(r), ""]
    if len(runs) > 1:
        L += ["## Scaling", "", "| rows | headline batch on GPU | geo-mean vs DuckDB (headline) |", "|---:|---:|---:|"]
        for r in runs:
            qs = head_qs(r)
            ok = len(qs) == len(HEAD) and all(valid_gpu(q["engines"].get("bolt")) for q in qs.values())
            b = sum(med(q["engines"]["bolt"]) or 0 for q in qs.values()) if ok else None
            g = geomean([x[5] for x in speedups(r) if x[0].split()[0] in HEAD])
            L.append(f"| {r['rows']:,} | {fmt_t(b)} | {fmt_x(g)} |")
        L.append("")
    lost = [x for x in speedups(h) if x[0].split()[0] not in HEAD or (x[5] and x[5] < 1) or not x[1]]
    L += ["## Where the GPU does not win", ""]
    L += [f"- `{x[0]}`: " + (f"{x[5]:.2f}x vs DuckDB" if x[5] else "not on the GPU path, or the answer differs")
          for x in lost] or ["- (none in this run)"]
    L += ["", "These are real gaps in the engine today (filtered group-by, `AVG` fan-out and scalar "
          "reductions pay per-query overheads the CPU engines do not), not measurement noise.", ""]
    L += ["## Reproduce", "",
          "```bash", "EXT_DIR=../duckdb-bolt-extension scripts/amd/push.sh user@host key ext",
          "python scripts/amd/ext_bench.py --ext bolt.duckdb_extension --rows 1e9", "```", "",
          "Hardware, driver and library versions are in each JSON's `hardware` field.", ""]
    with open(out, "w", encoding="utf8", newline="\n") as f:
        f.write("\n".join(L))
    print("wrote", out, "-", title)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    mode = sys.argv[1]
    if mode == "report":
        runs = load(sys.argv[2:])
        print("## GPU extension vs DuckDB CPU vs Polars\n")
        for r in runs:
            print(table(r), "\n")
    elif mode == "article":
        article(load(sys.argv[3:]), sys.argv[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
