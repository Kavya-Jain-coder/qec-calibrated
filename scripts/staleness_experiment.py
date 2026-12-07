"""Main experiment: logical-error penalty of decoding with stale or uniform priors.

For each device, random synthetic patch, distance d and noise scale, and for each test day t:
  truth   = that day's calibration snapshot
  samples = one batch of shots from the truth circuit (shared by every decoder: paired comparison)
  decoders:
    oracle      priors from day t (the truth)
    stale_k     priors from the latest snapshot at least k days older than t
    avg7        priors averaged over the snapshots from days t-7 .. t-1 (no same-day data)
    uniform     every component at the median rate of its type on day t
Writes one CSV row per (task, day, decoder): shots and logical errors.

Usage: python scripts/staleness_experiment.py [--quick]
"""

from __future__ import annotations

import csv
import sys
import zlib
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pymatching

from qec.device import healthy_components, load_snapshots, noisy_circuit, random_patch, rates_from, uniform_rates

DEVICES = ["ibm_marrakesh", "ibm_fez", "ibm_kingston"]
DISTANCES = [3, 5, 7]
SCALES = {1.0: 20_000, 0.5: 50_000, 0.25: 200_000}      # scale -> shots per test day
PATCHES = 4
STALE_DAYS = [1, 3, 7, 14, 30]
FIRST_TEST_OFFSET, TEST_STEP = 30, 2                     # test days start 30 days into the history
OUT = ROOT / "results" / "staleness.csv"
FIELDS = ["device", "patch", "d", "scale", "day", "decoder", "age_days", "shots", "errors"]

_SNAPS: dict[str, list] = {}


def snaps_for(device):
    if device not in _SNAPS:
        _SNAPS[device] = load_snapshots(ROOT / "data" / "calibration" / device)
    return _SNAPS[device]


def run_task(task):
    device, p, d, scale, shots = task
    snaps = snaps_for(device)
    dates = [date.fromisoformat(s.date) for s in snaps]
    hq, he = healthy_components(snaps)
    rng = np.random.default_rng(zlib.crc32(f"{device}-{p}-{d}".encode()))
    patch = random_patch(d, d, hq, he, rng)

    cache = {}
    def matcher(key, rates):
        if key not in cache:
            dem = noisy_circuit(d, d, rates).detector_error_model(decompose_errors=True)
            cache[key] = pymatching.Matching.from_detector_error_model(dem)
        return cache[key]
    single = lambda i: rates_from([snaps[i]], patch, scale)

    def latest_before(t_date, k):
        cands = [i for i, dt in enumerate(dates) if dt <= t_date - timedelta(days=k)]
        return cands[-1] if cands else None

    rows = []
    first = dates[0] + timedelta(days=FIRST_TEST_OFFSET)
    test_idx = [i for i, dt in enumerate(dates) if dt >= first][::TEST_STEP]
    for t in test_idx:
        truth = single(t)
        circuit = noisy_circuit(d, d, truth)
        sampler = circuit.compile_detector_sampler(seed=zlib.crc32(f"{device}-{p}-{d}-{scale}-{t}".encode()))
        det, obs = sampler.sample(shots, separate_observables=True)
        decoders = {"oracle": (("day", t), lambda: truth, 0)}
        for k in STALE_DAYS:
            i = latest_before(dates[t], k)
            if i is not None:
                decoders[f"stale_{k}"] = (("day", i), lambda i=i: single(i), (dates[t] - dates[i]).days)
        window = [i for i, dt in enumerate(dates) if dates[t] - timedelta(days=7) <= dt < dates[t]]
        if window:
            decoders["avg7"] = (("avg7", t), lambda w=window: rates_from([snaps[i] for i in w], patch, scale), 1)
        decoders["uniform"] = (("uniform", t), lambda: uniform_rates(truth), 0)
        for name, (key, make, age) in decoders.items():
            pred = matcher(key, make()).decode_batch(det)
            errors = int(np.sum(np.any(pred != obs, axis=1)))
            rows.append({"device": device, "patch": p, "d": d, "scale": scale, "day": snaps[t].date,
                         "decoder": name, "age_days": age, "shots": shots, "errors": errors})
        # Day-t DEMs are reused as stale priors for later days; drop avg/uniform entries to bound memory.
        for key in [k for k in cache if k[0] != "day"]:
            del cache[key]
    return task, rows


def main():
    quick = "--quick" in sys.argv
    devices = DEVICES[:1] if quick else DEVICES
    patches = 1 if quick else PATCHES
    scales = {0.5: 5_000} if quick else SCALES
    out = OUT.with_name("staleness_quick.csv") if quick else OUT

    done = set()
    if out.exists():
        with out.open() as f:
            done = {(r["device"], int(r["patch"]), int(r["d"]), float(r["scale"])) for r in csv.DictReader(f)}
    tasks = [(dev, p, d, sc, n) for dev in devices for p in range(patches) for d in DISTANCES
             for sc, n in scales.items() if (dev, p, d, sc) not in done]
    tasks.sort(key=lambda t: -t[2] * t[4])      # biggest first for better load balance
    print(f"{len(tasks)} tasks to run ({len(done)} already done)", flush=True)

    new = not out.exists()
    with out.open("a", newline="") as f, Pool(8) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for n, (task, rows) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            w.writerows(rows)
            f.flush()
            print(f"[{n}/{len(tasks)}] {task[:4]} -> {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
