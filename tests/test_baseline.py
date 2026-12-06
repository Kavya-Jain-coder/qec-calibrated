import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pymatching
from qec.baseline import surface_code_task


def logical_error(d, p, shots=40_000):
    c = surface_code_task(d, p)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    det, obs = c.compile_detector_sampler(seed=1).sample(shots, separate_observables=True)
    return np.mean(np.any(m.decode_batch(det) != obs, axis=1))


def test_noiseless_code_never_fails():
    assert logical_error(3, 0.0, shots=2_000) == 0


def test_below_threshold_distance_helps():
    assert logical_error(5, 0.003) < 0.7 * logical_error(3, 0.003)


def test_above_threshold_distance_hurts():
    assert logical_error(5, 0.012) > logical_error(3, 0.012)


def test_circuit_has_expected_size():
    c = surface_code_task(5, 0.001)
    d, half = 5, (5**2 - 1) // 2
    assert len(c.get_final_qubit_coordinates()) == 2 * d**2 - 1   # 25 data + 24 measure qubits
    # Z-memory: Z checks in round 1, X and Z checks in rounds 2..d, Z checks from final data readout
    assert c.num_detectors == half + 2 * half * (d - 1) + half
    assert c.num_observables == 1
