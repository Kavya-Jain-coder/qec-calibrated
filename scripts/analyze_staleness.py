"""Penalty of each decoder relative to the oracle, with cluster-bootstrap confidence intervals.

Penalty = (total logical errors with decoder X) / (total logical errors with oracle priors), on the
same shots. Bootstrap resamples whole (device, patch, day) units, so the CI accounts for
correlation between decoders evaluated on the same samples and between days of one patch.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "staleness.csv"
ORDER = ["stale_1", "stale_3", "stale_7", "stale_14", "stale_30", "uniform", "avg7"]


def load(path):
    import csv
    data = defaultdict(lambda: defaultdict(dict))   # (d, scale) -> unit -> decoder -> (errors, shots)
    for r in csv.DictReader(path.open()):
        unit = (r["device"], r["patch"], r["day"])
        data[(int(r["d"]), float(r["scale"]))][unit][r["decoder"]] = (int(r["errors"]), int(r["shots"]))
    return data


def penalty(units, dec, idx):
    num = sum(units[i][dec][0] for i in idx)
    den = sum(units[i]["oracle"][0] for i in idx)
    return num / den if den else np.nan


def summarize(data, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for key in sorted(data):
        units = [u for u in data[key].values() if all(k in u for k in ["oracle", *ORDER])]
        idx = np.arange(len(units))
        res = {"units": len(units),
               "oracle_ler": sum(u["oracle"][0] for u in units) / sum(u["oracle"][1] for u in units),
               "oracle_errors": sum(u["oracle"][0] for u in units)}
        boots = rng.integers(0, len(units), size=(n_boot, len(units)))
        for dec in ORDER:
            est = penalty(units, dec, idx)
            bs = np.array([penalty(units, dec, b) for b in boots])
            res[dec] = (est, *np.nanpercentile(bs, [2.5, 97.5]))
        out[key] = res
    return out


if __name__ == "__main__":
    s = summarize(load(CSV))
    print(f"{'d':>2} {'scale':>5} {'units':>5} {'oracle LER':>10} {'err':>6}  " + "  ".join(f"{k:>17}" for k in ORDER))
    for (d, sc), r in s.items():
        cells = "  ".join(f"{r[k][0]:5.2f} [{r[k][1]:4.2f},{r[k][2]:4.2f}]" for k in ORDER)
        print(f"{d:>2} {sc:>5} {r['units']:>5} {r['oracle_ler']:>10.2e} {r['oracle_errors']:>6}  {cells}")
