"""Figures and summary numbers for the write-up."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from analyze_staleness import load, summarize
from qec.device import load_snapshots

RES = ROOT / "results"
COL = {3: "#4C72B0", 5: "#DD8452", 7: "#55A868"}
data = load(RES / "staleness.csv")
summ = summarize(data)
out = {}

# ---------------------------------------------------------------- paired test: avg7 vs stale_1
rng = np.random.default_rng(1)
paired = {}
for key, units in data.items():
    u = [x for x in units.values() if "avg7" in x and "stale_1" in x]
    a = np.array([x["avg7"][0] for x in u]); s = np.array([x["stale_1"][0] for x in u])
    b = rng.integers(0, len(u), size=(4000, len(u)))
    ratio = a.sum() / s.sum(); bs = a[b].sum(1) / s[b].sum(1)
    paired[f"d{key[0]}_s{key[1]}"] = (ratio, *np.percentile(bs, [2.5, 97.5]))
out["avg7_over_stale1"] = paired

# ---------------------------------------------------------------- per-device consistency
per_dev = {}
for key, units in data.items():
    for dev in ("ibm_marrakesh", "ibm_fez", "ibm_kingston"):
        u = [x for k, x in units.items() if k[0] == dev]
        o = sum(x["oracle"][0] for x in u)
        per_dev.setdefault(f"d{key[0]}_s{key[1]}", {})[dev] = {
            dec: sum(x[dec][0] for x in u) / o for dec in ("stale_1", "stale_30", "uniform", "avg7")}
out["per_device"] = per_dev

# ---------------------------------------------------------------- error-suppression factor Lambda
lam = {}
for sc in (0.25, 0.5):
    for dec in ("oracle", "stale_1", "stale_30", "uniform", "avg7"):
        ler = {d: summ[(d, sc)]["oracle_ler"] * (1 if dec == "oracle" else summ[(d, sc)][dec][0]) for d in (3, 5, 7)}
        lam.setdefault(str(sc), {})[dec] = {"3->5": ler[3] / ler[5], "5->7": ler[5] / ler[7]}
out["lambda"] = lam

# ---------------------------------------------------------------- Fig 1: penalty vs prior age
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ax = axes[0]
ages = [0, 1, 3, 7, 14, 30]
for d in (3, 5, 7):
    r = summ[(d, 0.5)]
    y = [1.0] + [r[f"stale_{k}"][0] for k in ages[1:]]
    lo = [1.0] + [r[f"stale_{k}"][1] for k in ages[1:]]
    hi = [1.0] + [r[f"stale_{k}"][2] for k in ages[1:]]
    ax.plot(ages, y, "o-", color=COL[d], label=f"d = {d}: single snapshot")
    ax.fill_between(ages, lo, hi, color=COL[d], alpha=0.15)
    ax.axhline(r["uniform"][0], color=COL[d], ls=":", lw=1.5)
    ax.axhline(r["avg7"][0], color=COL[d], ls="--", lw=1.5)
ax.plot([], [], "k:", label="uniform priors"); ax.plot([], [], "k--", label="7-day average (no same-day data)")
ax.set_xscale("symlog", linthresh=1); ax.set_xticks(ages); ax.set_xticklabels(ages)
ax.set_xlabel("age of calibration used for decoder priors (days)")
ax.set_ylabel("logical error rate / same-day priors")
ax.set_title("Prior staleness (noise scale 0.5, 3 devices, 12 patches)", fontsize=10)
ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.3)

ax = axes[1]
ds = np.array([3, 5, 7])
for dec, st in (("stale_1", "o-"), ("stale_30", "s-"), ("uniform", "^:"), ("avg7", "D--")):
    for sc, mk in ((0.5, None),):
        y = [summ[(d, sc)][dec][0] for d in ds]
        e = np.array([[y[i] - summ[(d, sc)][dec][1], summ[(d, sc)][dec][2] - y[i]] for i, d in enumerate(ds)]).T
        ax.errorbar(ds, y, yerr=e, fmt=st, capsize=3,
                    label={"stale_1": "1-day-old snapshot", "stale_30": "30-day-old snapshot",
                           "uniform": "uniform priors", "avg7": "7-day average"}[dec])
ax.set_xticks(ds); ax.set_xlabel("code distance d"); ax.set_ylabel("logical error rate / same-day priors")
ax.set_title("Penalty grows with distance", fontsize=10); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(RES / "fig_staleness.png", dpi=160)

# ---------------------------------------------------------------- Fig 2: calibration drift
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for dev, c in (("ibm_marrakesh", "C0"), ("ibm_fez", "C1"), ("ibm_kingston", "C2")):
    S = load_snapshots(ROOT / "data" / "calibration" / dev)
    ro = np.array([s.readout for s in S])
    edges = sorted(set.intersection(*[set(s.cz) for s in S]))
    cz = np.array([[s.cz[e] for e in edges] for s in S]); cz[cz >= 0.99] = np.nan
    for ax, a, name in ((axes[0], ro, "readout error"), (axes[1], cz, "CZ error")):
        ks, rho = [1, 2, 3, 5, 7, 14, 21, 30, 45, 60], []
        for k in ks:
            vals = []
            for t in range(k, len(a)):
                m = np.isfinite(a[t]) & np.isfinite(a[t - k])
                vals.append(spearmanr(a[t][m], a[t - k][m])[0])
            rho.append(np.mean(vals))
        ax.plot(ks, rho, "o-", color=c, label=dev.replace("ibm_", ""))
        ax.set_title(f"{name}: rank correlation with k days earlier", fontsize=9)
        ax.set_xlabel("lag k (snapshots)"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    frac = (ro >= 0.2).mean(1)
    axes[2].plot(range(len(frac)), 100 * frac, color=c, lw=1, label=dev.replace("ibm_", ""))
    out.setdefault("drift", {})[dev] = {
        "readout_median": float(np.median(ro)),
        "qubits_ever_readout_ge_0.2": float(np.mean((ro >= 0.2).any(0))),
        "cz_median": float(np.nanmedian(cz)),
        "snapshots": len(S)}
axes[0].legend(fontsize=8)
axes[2].set_title("qubits with readout error >= 20% (%)", fontsize=9)
axes[2].set_xlabel("snapshot index (days)"); axes[2].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(RES / "fig_drift.png", dpi=160)

(RES / "summary.json").write_text(json.dumps(
    {"penalties": {f"d{k[0]}_s{k[1]}": v for k, v in summ.items()}, **out}, indent=1, default=float))
print(json.dumps(out["avg7_over_stale1"], indent=0, default=lambda x: round(float(x), 3)))
print("Lambda:", json.dumps(lam, default=lambda x: round(float(x), 3)))
print("per-device d7 s0.5:", json.dumps(per_dev["d7_s0.5"], default=lambda x: round(float(x), 3)))
print("drift:", json.dumps(out["drift"], default=lambda x: round(float(x), 4)))

# ---------------------------------------------------------------- robustness + ablation table
import csv as _csv
from collections import defaultdict as _dd
rob = _dd(lambda: _dd(dict))
for r in _csv.DictReader((RES / "robustness.csv").open()):
    rob[(r["experiment"], int(r["d"]))][(r["device"], r["patch"], r["day"])][r["decoder"]] = int(r["errors"])
rng = np.random.default_rng(2)
robust = {}
for key, units_d in sorted(rob.items()):
    units = list(units_d.values()); o = np.array([u["oracle"] for u in units])
    b = rng.integers(0, len(units), (3000, len(units)))
    for dec in [k for k in units[0] if k != "oracle"]:
        x = np.array([u[dec] for u in units])
        robust[f"{key[0]}_d{key[1]}_{dec}"] = (x.sum() / o.sum(), *np.percentile(x[b].sum(1) / o[b].sum(1), [2.5, 97.5]))
s = json.loads((RES / "summary.json").read_text()); s["robustness"] = robust
(RES / "summary.json").write_text(json.dumps(s, indent=1, default=float))
print("robustness:", {k: round(v[0], 3) for k, v in robust.items()})
