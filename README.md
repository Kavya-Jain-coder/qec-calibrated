# Stale Priors: how calibration drift degrades surface-code decoding

**📄 [Paper (PDF, 5 pages)](paper/paper.pdf)**

Matching decoders work best when their priors match the device noise, and those priors usually
come from the device calibration. Calibrations drift. This project measures **how much logical
performance is lost when the decoder's priors come from an outdated calibration**, using
**83–85 days of real daily calibration snapshots from three 156-qubit IBM Heron processors**
(`ibm_marrakesh`, `ibm_fez`, `ibm_kingston`).

![Staleness results](results/fig_staleness.png)

## Results

Logical error rate relative to same-day priors (noise scale 0.5, 3 devices, 12 patches, 328 test
days, 95% cluster-bootstrap intervals):

| Decoder priors | d = 3 | d = 5 | d = 7 |
|---|---|---|---|
| Same day (oracle) | 1 | 1 | 1 |
| 1 day old | 1.09 [1.07, 1.12] | 1.15 [1.13, 1.17] | 1.27 [1.24, 1.31] |
| 30 days old | 1.11 [1.08, 1.13] | 1.20 [1.18, 1.22] | 1.37 [1.34, 1.41] |
| Uniform (median rates) | 1.14 [1.12, 1.16] | 1.24 [1.23, 1.26] | 1.41 [1.38, 1.44] |
| Average of the previous 7 days | 1.06 [1.04, 1.07] | 1.12 [1.10, 1.13] | 1.22 [1.19, 1.24] |

1. **Calibration-aware priors matter, and more so at larger distance.** Uniform priors cost
   14% / 24% / 41% and cut the error-suppression factor Λ₅/₇ from 2.39 to 2.11.
2. **Staleness hits within a day.** One-day-old priors already lose 9–27%; there is little
   further loss between 7 and 30 days.
3. **Readout drift is the main cause.** Ablation at d = 7: stale readout priors alone cost
   +20%, coherence +5.6%, CZ +3.4%, single-qubit gates 0%. Up to 48% of a device's qubits
   show transient readout degradations (≥ 20%) within three months.
4. **Averaging recent days is safer than a single snapshot.** It beats the one-day-old
   snapshot in all 9 (distance, scale) settings (paired ratio 0.94–0.97), mainly on the
   outlier-prone device.
5. **Robustness.** If part of the day-to-day variation is calibration estimation noise
   (3-day smoothed truth), the one-day penalty at d = 7 falls to 11%, while uniform priors
   still cost 30%.

**Practical takeaway:** refresh readout-error priors daily; gate and coherence priors are much
less sensitive over that timescale.

## Method in brief

- **Noise model:** Stim rotated surface-code memories (d rounds). Every operation gets the error
  rate of the device component it is mapped to: depolarizing after H (√X error) and CX (CZ
  error), readout and reset flips, and T1/T2 damping on every qubit for each layer's duration
  (including the 2.7 µs readout).
- **Synthetic patches:** heavy-hex can't host the rotated code natively, so code qubits and
  couplings are mapped at random to distinct device qubits and couplers, fixed across days, so
  each component carries its real history. Out-of-service components are excluded; transient
  degradations are kept.
- **Paired decoding:** for each test day, one batch of shots from that day's noise is decoded by
  every decoder (PyMatching), so differences are measured on identical samples.
- **Validation:** uniform-noise threshold reproduced (d = 3–11 curves cross at p ≈ 0.74–0.80%);
  12 automated tests.

**Limits:** a calibration-derived Pauli model (no leakage, crosstalk or correlated errors);
synthetic patches, not a physical embedding, so absolute logical error rates are not device
predictions; three devices of one family over three months; d ≤ 7; MWPM only. See the paper's
limitations section.

## Related work

Calibrated priors beating uniform ones is known ([Sivak et al. 2024](https://arxiv.org/abs/2406.02700),
[Hockings et al. 2025](https://arxiv.org/abs/2502.21044)), and IBM surface-code experiments
decode with calibration-derived priors ([Vezvaee et al. 2025](https://arxiv.org/abs/2510.18847)).
This project adds the **across-day axis**: penalty versus calibration age on real calibration
histories, its attribution to error types, and multi-day averaging.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install stim pymatching sinter numpy scipy matplotlib pytest
.venv/bin/pytest -q                                   # 12 tests
.venv/bin/python scripts/baseline_threshold.py        # uniform-noise threshold
.venv/bin/python scripts/staleness_experiment.py      # main experiment (~1 h on 8 cores)
.venv/bin/python scripts/robustness_experiment.py     # smoothed truth + ablation
.venv/bin/python scripts/figures.py                   # figures + results/summary.json
cd paper && tectonic paper.tex
```

The calibration snapshots are included in `data/calibration/`. Re-downloading them
(`scripts/fetch_calibrations.py <backend>`) needs an IBM Quantum account but no QPU time.

## Layout

```
src/qec/baseline.py      uniform-noise surface-code circuits
src/qec/device.py        calibration loading, synthetic patches, calibrated noise models
scripts/                 experiments, analysis, figures, calibration download
data/calibration/        daily snapshots for three IBM Heron devices
results/                 raw CSVs, figures, summary.json
paper/                   LaTeX source and PDF
tests/                   pytest suite
```

## License

MIT
