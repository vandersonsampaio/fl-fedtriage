"""Compares the two pilot runs (run1/, run2/) file by file: per-round accuracy CSVs (all columns but the timing ones),
per-client logs and per-round group measures must be identical. Reports the time per round of each arm from run1
(6 jobs in parallel, one thread each) and the projected duration of the campaign."""
import glob
import os

import pandas as pd

P = "results/p3_and_or_confirmation/pilot"
TIMING = {"sec", "server_sec", "pretrain_sec", "resumed_from"}
JOBS = {"bloodmnist": (190, 250), "mnist": (380, 150)}  # jobs per arm, rounds

lines, ok = [], True
files = sorted(glob.glob(f"{P}/run1/raw/*/*/*"))
for f in files:
    g = f.replace("/run1/", "/run2/")
    if not os.path.exists(g):
        ok = False
        lines.append(f"MISSING in run2: {g}")
        continue
    a, b = pd.read_csv(f), pd.read_csv(g)
    cols = [c for c in a.columns if c not in TIMING]
    same = a[cols].equals(b[cols])
    ok &= same
    lines.append(f"{'identical' if same else 'DIFFERENT'}: {os.path.relpath(f, P + '/run1')} ({len(a)} rows)")
csvs = [f for f in files if f.endswith("seed72.csv")]
ok &= len(csvs) == 8 and len(files) == 24
lines.append(f"files compared: {len(files)} (expected 24: 8 jobs x accuracy, client log, round log); "
             f"determinism: {'PASS' if ok else 'FAIL'}")

total = 0.0
for f in sorted(glob.glob(f"{P}/run1/raw/*/*/*seed72.csv")):
    ds, sys = f.split("/")[-3], f.split("/")[-2]
    d = pd.read_csv(f)
    per_round = d["sec"].iloc[-1] / d["round"].iloc[-1]
    n, rounds = JOBS[ds]
    total += per_round * rounds * n
    lines.append(f"time per round {ds} {sys}: {per_round:.2f} s (6 jobs in parallel)")
lines.append(f"projected campaign: {total / 6 / 3600:.1f} h of wall clock with 6 jobs in parallel")
print("\n".join(lines))
