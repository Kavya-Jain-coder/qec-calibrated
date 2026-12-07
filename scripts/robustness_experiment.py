"""Two checks on the main result (run after staleness_experiment.py; same patches and seeds).

1. Smoothed truth. The main experiment treats each day's snapshot as the true noise. If part of
   the day-to-day variation is estimation noise in the calibration itself, that overstates the
   penalty of stale priors. Here the truth for day t is the mean of the snapshots of days
   t-1, t, t+1, and every decoder is the same as before (oracle = that smoothed truth).
2. Ablation. With snapshot truth, priors are fresh except for one error type taken from the
   1-day-old snapshot: readout (and reset), two-qubit gates, or coherence (T1/T2 idling).
   This attributes the 1-day staleness penalty to a source.
"""

from __future__ import annotations

import csv
import sys
import zlib
from dataclasses import replace
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pymatching

from qec.device import healthy_components, noisy_circuit, random_patch, rates_from, uniform_rates
from staleness_experiment import DEVICES, FIRST_TEST_OFFSET, TEST_STEP, snaps_for

DISTANCES = [5, 7]
SCALE, SHOTS, PATCHES = 0.5, 50_000, 2
OUT = ROOT / "results" / "robustness.csv"
FIELDS = ["experiment", "device", "patch", "d", "scale", "day", "decoder", "shots", "errors"]


def run_task(task):
    device, p, d = task
    snaps = snaps_for(device)
    dates = [date.fromisoformat(s.date) for s in snaps]
    hq, he = healthy_components(snaps)
    rng = np.random.default_rng(zlib.crc32(f"{device}-{p}-{d}".encode()))   # same patch as the main run
    patch = random_patch(d, d, hq, he, rng)
    match = lambda r: pymatching.Matching.from_detector_error_model(
        noisy_circuit(d, d, r).detector_error_model(decompose_errors=True))
    one = lambda i: rates_from([snaps[i]], patch, SCALE)

    def prev(t, k=1):
        c = [i for i, dt in enumerate(dates) if dt <= dates[t] - timedelta(days=k)]
        return c[-1] if c else None

    rows = []
    first = dates[0] + timedelta(days=FIRST_TEST_OFFSET)
    test_idx = [i for i, dt in enumerate(dates) if dt >= first and i + 1 < len(snaps)][::TEST_STEP]

    def evaluate(exp, t, truth, decoders):
        c = noisy_circuit(d, d, truth)
        det, obs = c.compile_detector_sampler(
            seed=zlib.crc32(f"{exp}-{device}-{p}-{d}-{t}".encode())).sample(SHOTS, separate_observables=True)
        for name, prior in decoders.items():
            err = int(np.sum(np.any(match(prior).decode_batch(det) != obs, axis=1)))
            rows.append({"experiment": exp, "device": device, "patch": p, "d": d, "scale": SCALE,
                         "day": snaps[t].date, "decoder": name, "shots": SHOTS, "errors": err})

    for t in test_idx:
        y, w = prev(t), [i for i, dt in enumerate(dates) if dates[t] - timedelta(days=7) <= dt < dates[t]]
        if y is None or not w:
            continue
        # 1. smoothed truth
        smooth = rates_from([snaps[t - 1], snaps[t], snaps[t + 1]], patch, SCALE)
        evaluate("smoothed", t, smooth, {"oracle": smooth, "stale_1": one(y), "uniform": uniform_rates(smooth),
                                         "avg7": rates_from([snaps[i] for i in w], patch, SCALE)})
        # 2. ablation with snapshot truth
        truth, old = one(t), one(y)
        evaluate("ablation", t, truth, {
            "oracle": truth, "stale_1": old,
            "stale_readout": replace(truth, pm=old.pm, pr=old.pr),
            "stale_cz": replace(truth, p2=old.p2),
            "stale_coherence": replace(truth, idle=old.idle),
            "stale_sx": replace(truth, p1=old.p1)})
    return task, rows


def main():
    tasks = [(dev, p, d) for dev in DEVICES for p in range(PATCHES) for d in DISTANCES]
    tasks.sort(key=lambda t: -t[2])
    with OUT.open("w", newline="") as f, Pool(8) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for n, (task, rows) in enumerate(pool.imap_unordered(run_task, tasks), 1):
            w.writerows(rows)
            f.flush()
            print(f"[{n}/{len(tasks)}] {task}", flush=True)


if __name__ == "__main__":
    main()
