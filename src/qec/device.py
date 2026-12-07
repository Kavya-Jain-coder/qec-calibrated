"""Surface-code circuits whose noise comes from real IBM calibration snapshots.

A rotated surface-code memory cannot be laid out natively on heavy-hex hardware, so we use a
*synthetic patch*: every code qubit is assigned a distinct physical qubit, and every code
coupling (pair of qubits that interact via CX) a distinct physical CZ coupler. The assignment
is fixed across days, so each circuit component carries the real day-to-day history of the
device component it is mapped to. Results are averaged over many random patches.

Noise model (per component, per snapshot):
  H                 DEPOLARIZE1(sx error)
  CX                DEPOLARIZE2(cz error of the mapped coupler)
  M / MR            X_ERROR(readout error) before the measurement
  R / MR            X_ERROR(init error) after the reset
  every layer       Pauli-twirled amplitude/phase damping on every qubit not being measured,
                    for the layer's duration (SX 36 ns, CZ 68 ns, readout+reset readout_length)
All probabilities are multiplied by `scale` (T1/T2 divided by it) to project to better devices,
and floored at FLOOR so every channel exists in every model: DEMs built from different snapshots
then have identical structure and differ only in their weights.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim

FLOOR = 1e-7
OUT_OF_SERVICE = 0.99   # IBM reports gate error 1.0 for components taken out of service


@dataclass
class Snapshot:
    date: str
    t1: np.ndarray          # seconds
    t2: np.ndarray
    readout: np.ndarray
    init: np.ndarray
    sx: np.ndarray
    cz: dict[tuple[int, int], float]
    len_sx: float           # seconds
    len_cz: float
    len_meas: np.ndarray    # seconds, per qubit


def _fill(a: np.ndarray) -> np.ndarray:
    a = a.astype(float)
    a[~np.isfinite(a)] = np.nanmedian(a)
    return a


def load_snapshots(directory: str | Path) -> list[Snapshot]:
    snaps = []
    for f in sorted(Path(directory).glob("*.json")):
        s = json.loads(f.read_text())
        q = s["qubits"]
        get = lambda k: np.array([x[k] if x[k] is not None else np.nan for x in q], float)
        n = len(q)
        sx = np.array([s["gates"]["sx"].get(str(i)) or np.nan for i in range(n)], float)
        cz = {}
        for key, v in s["gates"]["cz"].items():
            a, b = map(int, key.split("-"))
            cz[(min(a, b), max(a, b))] = v if v is not None else np.nan
        L = s["gates"]["lengths"]
        snaps.append(Snapshot(
            date=f.stem,
            t1=_fill(get("T1")) * 1e-6, t2=_fill(get("T2")) * 1e-6,
            readout=_fill(get("readout_error")), init=_fill(get("init_error")), sx=_fill(sx),
            cz=cz, len_sx=L["sx"] * 1e-9, len_cz=L["cz"] * 1e-9,
            len_meas=_fill(get("readout_length")) * 1e-9))
    return snaps


def healthy_components(snaps: list[Snapshot]) -> tuple[list[int], list[tuple[int, int]]]:
    """Qubits and couplers never marked out of service (gate error 1.0) in any snapshot.

    Out-of-service components are a layout problem: a real experiment routes around them.
    Transient degradations (e.g. readout error jumping above 20% for a few days) are kept,
    because a decoder with stale priors cannot anticipate them; that is part of what we measure.
    """
    nq = len(snaps[0].t1)
    q_ok = [i for i in range(nq) if all(s.sx[i] < OUT_OF_SERVICE for s in snaps)]
    edges = set.intersection(*[set(s.cz) for s in snaps])
    e_ok = sorted(e for e in edges if all(np.isfinite(s.cz[e]) and s.cz[e] < OUT_OF_SERVICE for s in snaps))
    return q_ok, e_ok


def code_structure(d: int, rounds: int) -> tuple[stim.Circuit, list[int], list[tuple[int, int]]]:
    """Noiseless rotated-memory-Z circuit, its qubits, and its distinct CX couplings."""
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=rounds)
    flat = c.flattened()
    qubits = sorted(c.get_final_qubit_coordinates())
    pairs = set()
    for inst in flat:
        if inst.name == "CX":
            t = [x.value for x in inst.targets_copy()]
            for a, b in zip(t[::2], t[1::2]):
                pairs.add((min(a, b), max(a, b)))
    return c, qubits, sorted(pairs)


@dataclass
class Patch:
    """Fixed assignment of code qubits/couplings to device qubits/couplers."""
    qubit_map: dict[int, int]
    pair_map: dict[tuple[int, int], tuple[int, int]]


def random_patch(d: int, rounds: int, healthy_q: list[int], healthy_e: list[tuple[int, int]],
                 rng: np.random.Generator) -> Patch:
    _, qubits, pairs = code_structure(d, rounds)
    if len(qubits) > len(healthy_q):
        raise ValueError(f"device too small for d={d}: needs {len(qubits)} qubits")
    qs = rng.choice(len(healthy_q), size=len(qubits), replace=False)
    # Couplers: distinct where possible; if the device has fewer healthy couplers than the code
    # has couplings (d=7 on a 156-qubit heavy-hex needs 168 vs ~167), reuse only the deficit.
    k = min(len(pairs), len(healthy_e))
    es = list(rng.choice(len(healthy_e), size=k, replace=False))
    es += list(rng.choice(len(healthy_e), size=len(pairs) - k, replace=True))
    return Patch({q: healthy_q[i] for q, i in zip(qubits, qs)},
                 {p: healthy_e[i] for p, i in zip(pairs, es)})


@dataclass
class Rates:
    """Per-code-component error rates for one snapshot (or an average of snapshots)."""
    p1: dict[int, float]
    p2: dict[tuple[int, int], float]
    pm: dict[int, float]
    pr: dict[int, float]
    idle: dict[str, dict[int, tuple[float, float, float]]]   # layer kind -> qubit -> (px, py, pz)


def _damping(t: float, t1: float, t2: float) -> tuple[float, float, float]:
    t2 = min(t2, 2 * t1)
    px = py = (1 - math.exp(-t / t1)) / 4
    pz = max((1 - math.exp(-t / t2)) / 2 - px, 0.0)
    return px, py, pz


def rates_from(snaps: list[Snapshot], patch: Patch, scale: float = 1.0) -> Rates:
    """Rates for the patch from one snapshot, or the mean over several (error rates averaged)."""
    cl = lambda p: float(min(max(p * scale, FLOOR), 0.5))
    mean = lambda f: float(np.mean([f(s) for s in snaps]))
    p1, pm, pr, idle = {}, {}, {}, {"sx": {}, "cz": {}, "meas": {}}
    for q, dev in patch.qubit_map.items():
        p1[q] = cl(mean(lambda s: s.sx[dev]))
        pm[q] = cl(mean(lambda s: s.readout[dev]))
        pr[q] = cl(mean(lambda s: s.init[dev]))
        g1 = mean(lambda s: 1 / s.t1[dev]) * scale      # average decay *rates*, then convert back
        g2 = mean(lambda s: 1 / s.t2[dev]) * scale
        for kind, length in (("sx", mean(lambda s: s.len_sx)), ("cz", mean(lambda s: s.len_cz)),
                             ("meas", mean(lambda s: s.len_meas[dev]))):
            idle[kind][q] = tuple(max(x, FLOOR) for x in _damping(length, 1 / g1, 1 / g2))
    p2 = {pair: float(min(max(mean(lambda s: s.cz[dev]) * scale, FLOOR), 0.75))
          for pair, dev in patch.pair_map.items()}
    return Rates(p1, p2, pm, pr, idle)


def uniform_rates(rates: Rates) -> Rates:
    """Same model with every component replaced by the median of its type (a uniform-prior decoder)."""
    med = lambda d: {k: float(np.median(list(d.values()))) for k in d}
    idle = {kind: {q: tuple(np.median(np.array(list(v.values())), axis=0)) for q in v}
            for kind, v in rates.idle.items()}
    return Rates(med(rates.p1), med(rates.p2), med(rates.pm), med(rates.pr), idle)


def noisy_circuit(d: int, rounds: int, rates: Rates) -> stim.Circuit:
    """Insert the per-component noise into the noiseless memory circuit."""
    base, qubits, _ = code_structure(d, rounds)
    out = stim.Circuit()
    layer: list[stim.CircuitInstruction] = []

    def flush():
        names = {i.name for i in layer}
        kind = "meas" if names & {"M", "MR", "R"} else "cz" if "CX" in names else "sx" if "H" in names else None
        measured = set()
        for inst in layer:
            t = [x.value for x in inst.targets_copy()]
            if inst.name in ("M", "MR"):
                measured.update(t)
                for q in t:
                    out.append("X_ERROR", [q], pm_[q])
            out.append(inst)
            if inst.name == "H":
                for q in t:
                    out.append("DEPOLARIZE1", [q], rates.p1[q])
            elif inst.name == "CX":
                for a, b in zip(t[::2], t[1::2]):
                    out.append("DEPOLARIZE2", [a, b], rates.p2[(min(a, b), max(a, b))])
            elif inst.name in ("R", "MR"):
                for q in t:
                    out.append("X_ERROR", [q], rates.pr[q])
        if kind is not None:
            for q in qubits:
                if q not in measured:
                    out.append("PAULI_CHANNEL_1", [q], list(rates.idle[kind][q]))
        layer.clear()

    pm_ = rates.pm
    for inst in base.flattened():
        if inst.name == "TICK":
            flush()
            out.append("TICK")
        elif inst.name in ("R", "H", "CX", "M", "MR"):
            layer.append(inst)
        else:   # DETECTOR, OBSERVABLE_INCLUDE, QUBIT_COORDS: annotations refer to measurement records
            flush()
            out.append(inst)
    flush()
    return out
