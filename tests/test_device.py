import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pymatching
import pytest
import stim

from qec.device import (healthy_components, load_snapshots, noisy_circuit, random_patch, rates_from,
                        uniform_rates)

DATA = Path(__file__).resolve().parents[1] / "data" / "calibration" / "ibm_marrakesh"


@pytest.fixture(scope="module")
def setup():
    snaps = load_snapshots(DATA)
    hq, he = healthy_components(snaps)
    patch = random_patch(3, 3, hq, he, np.random.default_rng(7))
    return snaps, patch


def test_out_of_service_components_excluded(setup):
    snaps, _ = setup
    hq, he = healthy_components(snaps)
    assert all(s.sx[q] < 0.99 for s in snaps for q in hq)
    assert all(s.cz[e] < 0.99 for s in snaps for e in he)


def test_patch_is_injective_on_qubits(setup):
    _, patch = setup
    assert len(set(patch.qubit_map.values())) == len(patch.qubit_map)


def test_detectors_match_reference_circuit(setup):
    snaps, patch = setup
    c = noisy_circuit(3, 3, rates_from([snaps[0]], patch))
    ref = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    assert c.num_detectors == ref.num_detectors
    assert c.num_measurements == ref.num_measurements
    assert c.num_observables == 1


def test_dem_structure_identical_across_snapshots(setup):
    """Priors from any day must give the same decoding graph, differing only in weights."""
    snaps, patch = setup
    def skeleton(s):
        dem = noisy_circuit(3, 3, rates_from([s], patch)).detector_error_model(decompose_errors=True)
        return [str(inst.targets_copy()) for inst in dem.flattened() if inst.type == "error"]
    assert skeleton(snaps[0]) == skeleton(snaps[-1])


def test_rates_follow_the_mapped_device_component(setup):
    snaps, patch = setup
    s = snaps[-1]
    r = rates_from([s], patch)
    q, dev = next(iter(patch.qubit_map.items()))
    assert r.pm[q] == pytest.approx(min(max(s.readout[dev], 1e-7), 0.5))
    pair, edge = next(iter(patch.pair_map.items()))
    assert r.p2[pair] == pytest.approx(min(max(s.cz[edge], 1e-7), 0.75))


def test_window_average_of_identical_snapshots_is_the_snapshot(setup):
    snaps, patch = setup
    a, b = rates_from([snaps[5]], patch), rates_from([snaps[5]] * 4, patch)
    assert a.pm == pytest.approx(b.pm) and a.p2 == pytest.approx(b.p2)


def test_uniform_rates_are_uniform(setup):
    snaps, patch = setup
    u = uniform_rates(rates_from([snaps[0]], patch))
    assert len(set(u.p2.values())) == 1 and len(set(u.pm.values())) == 1


def _ler(truth, prior, shots=60_000):
    c = noisy_circuit(3, 3, truth)
    det, obs = c.compile_detector_sampler(seed=3).sample(shots, separate_observables=True)
    m = pymatching.Matching.from_detector_error_model(
        noisy_circuit(3, 3, prior).detector_error_model(decompose_errors=True))
    return np.mean(np.any(m.decode_batch(det) != obs, axis=1))


def test_calibration_aware_decoder_beats_uniform_on_an_outlier(setup):
    """Inject a readout outlier: the decoder that knows about it must do better."""
    snaps, patch = setup
    truth = rates_from([snaps[0]], patch, scale=0.5)
    q = next(iter(truth.pm))
    truth = replace(truth, pm={**truth.pm, q: 0.35})
    assert _ler(truth, truth) < 0.9 * _ler(truth, uniform_rates(truth))
