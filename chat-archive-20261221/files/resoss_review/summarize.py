"""Collect the 60 runs and calculate seed averages. Standard library only."""
from pathlib import Path
from statistics import mean, stdev
import json
import csv

base = Path(__file__).parent
runs = []
for f in ('pilot.json', 'pilot_extra.json'):
    record = json.loads((base / f).read_text(encoding='utf8'))
    assert record["steps"] == 500 and record["test_sequences"] == 2048
    runs.extend(record["runs"])
assert len(runs) == 60
with (base / "pilot_summary.csv").open("w", newline="", encoding="utf8") as fp:
    writer = csv.writer(fp)
    writer.writerow(["mode", "parameters", "lock_to_lock", "sd_lock_to_lock",
                     "ind_to_ind", "sd_ind_to_ind", "lock_to_ind", "sd_lock_to_ind", "ind_to_lock", "sd_ind_to_lock"])
    for m in ["radial", "mlp", "poly", "constant", "up", "down", "both", "both_B", "joint", "joint_B"]:
        vals = [r for r in runs if r["mode"] == m]
        row = [m, vals[0]["params"]]
        for train, test in [("locked","locked"), ("independent","independent"),
                            ("locked","independent"), ("independent","locked")]:
            chosen = [r for r in vals if r["train"] == train]
            assert sorted(v["seed"] for v in chosen) == [41,42,43]
            x = [r[test] for r in chosen]
            row.extend((mean(x), stdev(x)))
        writer.writerow(row)
        print(*row[:8])
