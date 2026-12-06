"""Week 1: reproduce the uniform-noise surface-code threshold (MWPM, SD6-style noise)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sinter
from qec.baseline import surface_code_task

OUT = Path(__file__).resolve().parents[1] / "results" / "baseline_threshold.csv"

def tasks():
    for d in (3, 5, 7, 9, 11):
        for p in (0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010):
            yield sinter.Task(circuit=surface_code_task(d, p), json_metadata={"d": d, "p": p, "r": d})

if __name__ == "__main__":
    stats = sinter.collect(num_workers=8, tasks=tasks(), decoders=["pymatching"],
                           max_shots=2_000_000, max_errors=2_000, save_resume_filepath=str(OUT),
                           print_progress=False)
    print(f"collected {len(stats)} points -> {OUT}")
