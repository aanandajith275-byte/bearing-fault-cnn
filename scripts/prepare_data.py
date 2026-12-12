"""Build data/cwru_12k_drive_end.npz from the original CWRU .mat files.

    python scripts/prepare_data.py /path/to/folder/with/mat/files

Expects the file naming of github.com/XiongMeijing/CWRU-1 (Data/Normal/Normal_<load>.mat and
Data/12k_DE/<fault>_<load>.mat). Keeps only the drive-end (DE) accelerometer channel.

Important: the healthy ("Normal") recordings were sampled at 48 kHz, the fault recordings at 12 kHz.
They are decimated by 4 (with an anti-aliasing filter) so every class has the same sampling rate.
Otherwise a model could tell "healthy" from "faulty" just by the sampling rate.
"""
import os
import sys

import numpy as np
import scipy.io as sio
from scipy.signal import decimate

CLASSES = ["Normal", "B007", "B014", "B021", "IR007", "IR014", "IR021", "OR007@6", "OR014@6", "OR021@6"]
NORMAL_ID = {0: "X097", 1: "X098", 2: "X099", 3: "X100"}     # load (hp) -> record id


def main(root):
    out = {}
    for c in CLASSES:
        for load in range(4):
            if c == "Normal":
                m = sio.loadmat(os.path.join(root, "Normal", f"Normal_{load}.mat"))
                x = m[f"{NORMAL_ID[load]}_DE_time"].ravel()
                x = decimate(x, 4, ftype="fir", zero_phase=True)          # 48 kHz -> 12 kHz
            else:
                m = sio.loadmat(os.path.join(root, "12k_DE", f"{c}_{load}.mat"))
                key = [k for k in m if k.endswith("_DE_time")][0]
                x = m[key].ravel()
            out[f"{c}|{load}"] = x.astype(np.float32)
            print(f"{c:8s} load {load} hp: {len(x):7d} samples = {len(x) / 12000:5.1f} s")
    np.savez_compressed(os.path.join(os.path.dirname(__file__), "..", "data", "cwru_12k_drive_end.npz"), **out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Data")
