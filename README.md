# qec-calibrated

**How fast does a calibration-aware QEC decoder go stale?** Surface-code (and later qLDPC)
logical error rates under real, drifting IBM Heron calibration data.

Work in progress. See `results/` for figures.

## Status

| Step | Status |
|---|---|
| Uniform-noise baseline: rotated surface code, SD6 noise, MWPM, d = 3–11 | ✅ threshold crossing p ≈ 0.74–0.80% |
| Calibration history: daily IBM Heron snapshots (90 days) | ⏳ |
| Calibration-derived non-uniform noise models | ⏳ |
| Calibration-aware vs uniform decoder; decoder staleness vs calibration age | ⏳ |
| Write-up | ⏳ |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install stim pymatching sinter numpy scipy matplotlib pytest
.venv/bin/python scripts/baseline_threshold.py && .venv/bin/python scripts/plot_baseline.py
.venv/bin/pytest -q
```
