"""Plot the uniform-noise threshold and locate the crossing of the d curves."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sinter

ROOT = Path(__file__).resolve().parents[1]
stats = sinter.read_stats_from_csv_files(ROOT / "results" / "baseline_threshold.csv")

def per_round(s):
    pl = s.errors / s.shots
    r = s.json_metadata["r"]
    return 1 - (1 - 2 * pl) ** (1 / r) if pl < 0.5 else np.nan   # per-round logical error, r = d rounds

rows = {}
for s in stats:
    d, p = s.json_metadata["d"], s.json_metadata["p"]
    pl = s.errors / s.shots
    se = np.sqrt(pl * (1 - pl) / s.shots)
    rows.setdefault(d, []).append((p, pl, se, s.shots, s.errors))
for d in sorted(rows):
    rows[d].sort()
    print(f"d={d:2d}  " + "  ".join(f"{p*100:.1f}%:{pl:.2e}" for p, pl, *_ in rows[d]))

# Threshold: where the d=5 and largest-d curves cross (log-log interpolation).
def crossing(d1, d2):
    a, b = np.array(rows[d1]), np.array(rows[d2])
    diff = np.log(b[:, 1]) - np.log(a[:, 1])
    i = np.where(np.diff(np.sign(diff)))[0][0]
    t = diff[i] / (diff[i] - diff[i + 1])
    return np.exp(np.log(a[i, 0]) + t * (np.log(a[i + 1, 0]) - np.log(a[i, 0])))
for d1, d2 in ((5, 7), (7, 9), (9, 11)):
    print(f"crossing d={d1}/{d2}: p = {crossing(d1, d2)*100:.3f}%")

fig, ax = plt.subplots(figsize=(6, 4.5))
sinter.plot_error_rate(ax=ax, stats=stats, x_func=lambda s: s.json_metadata["p"],
                       group_func=lambda s: f"d = {s.json_metadata['d']}",
                       failure_units_per_shot_func=lambda s: s.json_metadata["r"])
ax.loglog(); ax.grid(which="both", alpha=0.3)
ax.set_xlabel("physical error rate p"); ax.set_ylabel("logical error rate per round")
ax.set_title("Rotated surface code, uniform SD6 noise, MWPM")
h, l = ax.get_legend_handles_labels(); o = sorted(range(len(l)), key=lambda i: int(l[i].split("= ")[1]))
ax.legend([h[i] for i in o], [l[i] for i in o]); fig.tight_layout()
fig.savefig(ROOT / "results" / "baseline_threshold.png", dpi=150)
