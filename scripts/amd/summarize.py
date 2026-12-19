#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize an AMD run directory produced by scripts/amd/remote.sh.

    summarize.py tests <out_dir>   -> markdown: per-binary pass/fail vs the CUDA baseline
    summarize.py bench <out_dir>   -> markdown: criterion medians per workload and engine

Standard library only (runs on a bare host).
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_baseline():
    """Tests known to fail on the CUDA reference run of this commit."""
    path = os.path.join(HERE, "baseline_failures.txt")
    known = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                known.add(line)
    return known


def parse_test_log(path):
    passed = failed = ignored = 0
    failures, timed_out, crashed = [], False, False
    text = open(path, encoding="utf-8", errors="replace").read()
    for m in re.finditer(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", text, re.M):
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
    for m in re.finditer(r"^test (\S+) \.\.\. FAILED$", text, re.M):
        failures.append(m.group(1))
    if "TIMEOUT after" in text:
        timed_out = True
    exit_m = re.search(r"^exit (\d+)$", text, re.M)
    rc = int(exit_m.group(1)) if exit_m else None
    if rc not in (None, 0, 101) and not timed_out:
        crashed = True  # signal / abort: the binary died mid-run
    return passed, failed, ignored, failures, timed_out, crashed, rc


def summarize_tests(out):
    known = load_baseline()
    rows, new_failures, fixed = [], [], []
    tot_p = tot_f = 0
    for name in sorted(os.listdir(out)):
        if not (name.startswith("test_") and name.endswith(".log")):
            continue
        binary = name[len("test_"):-len(".log")]
        p, f, i, fails, to, crash, rc = parse_test_log(os.path.join(out, name))
        tot_p += p
        tot_f += f
        status = "TIMEOUT" if to else ("CRASH" if crash else ("ok" if f == 0 else "fail"))
        unexpected = [t for t in fails if f"{binary}::{t}" not in known]
        new_failures += [f"{binary}::{t}" for t in unexpected]
        rows.append((binary, p, f, i, status, len(unexpected)))
    for k in sorted(known):
        b, _, t = k.partition("::")
        log = os.path.join(out, f"test_{b}.log")
        if os.path.exists(log) and f"test {t} ... ok" in open(log, encoding="utf-8", errors="replace").read():
            fixed.append(k)
    md = ["## GPU test suite (AMD)", "", f"Total: **{tot_p} passed, {tot_f} failed**.", ""]
    md += ["| Binary | Passed | Failed | Ignored | Status | Not in CUDA baseline |", "|---|---:|---:|---:|---|---:|"]
    for b, p, f, i, s, u in rows:
        md.append(f"| `{b}` | {p} | {f} | {i} | {s} | {u} |")
    md += ["", f"### Failures not seen on the CUDA reference run ({len(new_failures)})", ""]
    md += [f"- `{t}`" for t in new_failures] or ["- none"]
    md += ["", f"### CUDA-baseline failures that pass here ({len(fixed)})", ""]
    md += [f"- `{t}`" for t in fixed] or ["- none"]
    return "\n".join(md) + "\n"


def fmt_ns(ns):
    if ns is None:
        return "—"
    for unit, div in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= div:
            return f"{ns / div:.3g} {unit}" if ns / div < 100 else f"{ns / div:.0f} {unit}"
    return f"{ns:.0f} ns"


ENGINE_ORDER = ["craton-bolt", "engine_execute", "duckdb", "polars", "cpu_reference"]


def criterion_medians(root):
    """{(group, bench): median_ns} from <root>/<group>/<bench>/new/estimates.json."""
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        if "estimates.json" in files and os.path.basename(dirpath) == "new":
            rel = os.path.relpath(os.path.dirname(dirpath), root).replace("\\", "/")
            parts = rel.split("/")
            if len(parts) < 2 or parts[0] == "report":
                continue
            try:
                est = json.load(open(os.path.join(dirpath, "estimates.json")))
                out[(parts[0], "/".join(parts[1:]))] = est["median"]["point_estimate"]
            except (OSError, KeyError, ValueError):
                pass
    return out


def summarize_bench(out):
    crit = os.path.join(out, "criterion")
    if not os.path.isdir(crit):
        return "## Benchmarks\n\nNo criterion output found.\n"
    # Merge runs that split one workload across processes (olap_1e9_bolt, ...).
    workloads = {}
    for label in sorted(os.listdir(crit)):
        meds = criterion_medians(os.path.join(crit, label))
        m = re.match(r"^(olap|compute)_(.+?)_(bolt|duckdb|polars)$", label)
        key = f"{m.group(1)}_{m.group(2)}" if m else label
        workloads.setdefault(key, {}).update(meds)
    md = ["## Benchmarks (criterion medians)", ""]
    for wl, meds in workloads.items():
        if not meds:
            continue
        engines = sorted({g for g, _ in meds}, key=lambda g: (ENGINE_ORDER.index(g) if g in ENGINE_ORDER else 99, g))
        benches = sorted({b for _, b in meds})
        md += [f"### {wl}", ""]
        gpu = next((e for e in ("craton-bolt", "engine_execute") if e in engines), None)
        cpus = [e for e in engines if e in ("duckdb", "polars", "cpu_reference")]
        header = "| Query | " + " | ".join(engines) + (" | Bolt vs best CPU |" if gpu and cpus else " |")
        md += [header, "|---|" + "---:|" * len(engines) + ("---:|" if gpu and cpus else "")]
        for b in benches:
            cells = [fmt_ns(meds.get((e, b))) for e in engines]
            extra = ""
            if gpu and cpus:
                g = meds.get((gpu, b))
                c = [meds[(e, b)] for e in cpus if (e, b) in meds]
                if g and c:
                    r = min(c) / g
                    extra = f" | **{r:.2f}×**" if r >= 1 else f" | {r:.2f}×"
                else:
                    extra = " | —"
            md.append(f"| `{b}` | " + " | ".join(cells) + extra + " |")
        md.append("")
    return "\n".join(md) + "\n"


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("tests", "bench"):
        print(__doc__)
        sys.exit(2)
    out = sys.argv[2]
    sys.stdout.reconfigure(encoding="utf-8")
    print(summarize_tests(out) if sys.argv[1] == "tests" else summarize_bench(out), end="")


if __name__ == "__main__":
    main()
