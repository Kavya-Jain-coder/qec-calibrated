"""Describe the calibration history: medians, missing values, and day-to-day drift."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
files = sorted((ROOT / "data" / "calibration" / "ibm_marrakesh").glob("*.json"))
snaps = [json.loads(f.read_text()) for f in files]
dates = [f.stem for f in files]
edges = sorted(set.intersection(*[set(s["gates"]["cz"]) for s in snaps]))
nq = len(snaps[0]["qubits"])

def arr(fn):
    return np.array([[fn(s, i) for i in range(nq)] for s in snaps], dtype=float)
ro = arr(lambda s, i: s["qubits"][i]["readout_error"])
t1 = arr(lambda s, i: s["qubits"][i]["T1"])
cz = np.array([[s["gates"]["cz"][e] if s["gates"]["cz"][e] is not None else np.nan for e in edges] for s in snaps], float)
sx = arr(lambda s, i: s["gates"]["sx"].get(str(i), np.nan))
print(f"{len(snaps)} snapshots {dates[0]} .. {dates[-1]}, {nq} qubits, {len(edges)} CZ edges in all snapshots")
for name, a in (("readout", ro), ("T1 (us)", t1), ("CZ", cz), ("SX", sx)):
    bad = np.isnan(a).mean()
    print(f"{name:9s} median {np.nanmedian(a):.4g}  p90 {np.nanpercentile(a,90):.4g}  p99 {np.nanpercentile(a,99):.4g}  missing {bad:.1%}  CZ==1 {np.mean(a>=0.99):.2%}")
# Drift: how well does day t-k predict day t (Spearman rank correlation across components, and median |log ratio|)
from scipy.stats import spearmanr
for name, a in (("readout", ro), ("CZ", np.where(cz >= 0.99, np.nan, cz))):
    out = []
    for k in (1, 3, 7, 14, 30, 60):
        r, lr = [], []
        for t in range(k, len(a)):
            x, y = a[t-k], a[t]; m = ~np.isnan(x) & ~np.isnan(y) & (x > 0) & (y > 0)
            r.append(spearmanr(x[m], y[m])[0]); lr.append(np.median(np.abs(np.log(y[m] / x[m]))))
        out.append(f"k={k}: rho={np.mean(r):.2f}, |log ratio|={np.mean(lr):.2f}")
    print(name, " | ".join(out))
