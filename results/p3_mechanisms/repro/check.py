"""Compares the 40-round instrumented reproduction jobs with the existing outputs (rounds 1-40) and the
instrumented new systems with their uninstrumented runs; reports the time per round of each pair."""
import glob
import os

import pandas as pd

R = "results/p3_mechanisms/repro"
REF = {"tri_all": "results/f3_confirmation", "sr_bin": "results/f3_confirmation", "cos_bin": "results/f3_confirmation",
       "tri_all_lam1": "results/f3_lam1", "cos_bin_lam1": "results/f3_cos_lam1"}
lines, ok = [], True
for f in sorted(glob.glob(f"{R}/inst/raw/*/*/*.csv")):
    ds, system, name = f.split("/")[-3:]
    ref = (f"{REF[system]}/raw/{ds}/{system}/{name}" if system in REF else f"{R}/plain/raw/{ds}/{system}/{name}")
    a, full = pd.read_csv(f), pd.read_csv(ref)
    b = full[full["round"] <= a["round"].max()]
    d = (a.accuracy.values - b.accuracy.values)
    same = len(a) == len(b) and float(abs(d).max()) == 0.0
    ok &= same
    rate_a = a.sec.iloc[0] / len(a)
    rate_b = full.sec.iloc[0] / len(full)
    rounds = os.path.exists(f.replace(".csv", ".rounds.csv.gz")) and len(pd.read_csv(f.replace(".csv", ".rounds.csv.gz")))
    lines.append(f"{ds} {system} {name}: rounds {len(a)}, max|d| = {abs(d).max():.3g} ({'match' if same else 'DIFFER'}) "
                 f"vs {ref.split('/raw/')[0]}; s/round (this run, 10 in parallel, vs reference job) {rate_a:.2f} vs {rate_b:.2f} (x{rate_a / rate_b:.2f}); "
                 f"rounds log {rounds}")
lines.append("ALL MATCH" if ok else "MISMATCH")
open(f"{R}/repro_check.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
