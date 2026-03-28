"""
NIYATI V0 — Sample Signal Generator
Generates two pre-defined sample CSV files for upload testing.
Sample A: known outer race fault at 1797 RPM
Sample B: known healthy signal at 1200 RPM

CSV format: two columns — time_s, acceleration_g
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from data_generator import generate_signal

def write_sample(path, fault_type, rpm, duration=0.15, snr=14, seed=7):
    t, x = generate_signal(fault_type, rpm=rpm, fs=12000.,
                            duration=duration, snr_db=snr, seed=seed)
    arr  = np.column_stack([t, x])
    np.savetxt(path, arr, delimiter=",",
               header="time_s,acceleration_g", comments="")
    print(f"  Written: {path}  ({len(t)} samples, fault={fault_type}, rpm={rpm})")

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out, exist_ok=True)
    write_sample(os.path.join(out, "sample_A_outer_1797rpm.csv"), "outer", 1797)
    write_sample(os.path.join(out, "sample_B_healthy_1200rpm.csv"), "healthy", 1200)
    write_sample(os.path.join(out, "sample_C_inner_1500rpm.csv"), "inner", 1500)
    print("Sample data written to data/")
