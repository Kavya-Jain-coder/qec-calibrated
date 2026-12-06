"""Uniform-noise surface-code memory experiments (the baseline every later result is compared to)."""

from __future__ import annotations

import stim


def surface_code_task(d: int, p: float, rounds: int | None = None, basis: str = "z") -> stim.Circuit:
    """Rotated surface-code memory experiment with uniform circuit-level depolarizing noise.

    Standard SD6-style noise: every gate, reset, measurement and idle step gets error rate p.
    rounds defaults to d (the usual choice, so time and space distances match).
    """
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=d,
        rounds=rounds or d,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )
