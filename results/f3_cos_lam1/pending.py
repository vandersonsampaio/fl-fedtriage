"""Prints the lines of jobs.txt whose output CSV does not exist yet, prefixed by the line number
(used by start.sh). A job interrupted mid-run has no CSV; triage_grid resumes it from its checkpoint."""
import os
import re

D = "results/f3_cos_lam1"
for n, line in enumerate(open(f"{D}/jobs.txt"), start=1):
    line = line.strip()
    if not line:
        continue
    g = dict(re.findall(r"--(\w+) (\S+)", line))
    path = f"{g['out']}/raw/{g['dataset']}/{g['system']}/a{g['alpha']}_{g['attack']}_seed{g['seed']}.csv"
    if not os.path.exists(path):
        print(n, line)
