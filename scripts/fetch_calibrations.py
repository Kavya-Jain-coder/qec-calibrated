"""Download daily calibration snapshots (no QPU time) for one IBM backend.

Run with the qiskit-ibm-runtime environment (saved account). Saves one JSON per distinct
calibration date: per-qubit T1/T2/readout/init errors and per-edge CZ, per-qubit SX errors.
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "ibm_marrakesh"
DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 90
OUT = Path(__file__).resolve().parents[1] / "data" / "calibration" / BACKEND
OUT.mkdir(parents=True, exist_ok=True)

backend = QiskitRuntimeService().backend(BACKEND)
now = datetime.now(timezone.utc)
for k in range(DAYS + 1):
    props = backend.properties(datetime=now - timedelta(days=k))
    if props is None:
        continue
    date = props.last_update_date.strftime("%Y-%m-%d")
    path = OUT / f"{date}.json"
    if path.exists():
        continue
    qubits = []
    for q, params in enumerate(props.qubits):
        d = {x.name: x.value for x in params}
        qubits.append({k_: d.get(k_) for k_ in ("T1", "T2", "readout_error", "prob_meas0_prep1",
                                                 "prob_meas1_prep0", "init_error", "readout_length")})
    gates = {"sx": {}, "cz": {}, "lengths": {}}
    for g in props.gates:
        if g.gate in ("sx", "cz"):
            p = {x.name: x.value for x in g.parameters}
            gates[g.gate]["-".join(map(str, g.qubits))] = p.get("gate_error")
            gates["lengths"].setdefault(g.gate, p.get("gate_length"))
    path.write_text(json.dumps({"backend": BACKEND, "last_update": props.last_update_date.isoformat(),
                                "qubits": qubits, "gates": gates}))
    print(date, flush=True)
print("done:", len(list(OUT.glob("*.json"))), "snapshots")
