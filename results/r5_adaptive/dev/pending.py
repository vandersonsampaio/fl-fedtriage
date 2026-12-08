"""Prints the lines of jobs.txt whose output CSV does not exist yet, prefixed by the line number
(used by start.sh). A job interrupted mid-run has no CSV; if it saved a checkpoint, triage_grid resumes it."""
import os
import re
import sys

D = "results/r5_adaptive/dev"
for n, line in enumerate(open(f"{D}/jobs.txt"), start=1):
    line = line.strip()
    if not line:
        continue
    g = dict(re.findall(r"--(\w+) (\S+)", line))
    tag = "@stmedian" if g.get("server_steps") == "median" else ""
    path = f"{g['out']}/raw/{g['dataset']}/{g['system']}{tag}/a{g['alpha']}_{g['attack']}_seed{g['seed']}.csv"
    if not os.path.exists(path):
        print(n, line.replace("venv/bin/python", "../fl-fedmed/venv/bin/python", 1))
