# -*- coding: utf-8 -*-
"""
BCI Competition IV dataset 2a epochs for the deep-network comparisons (article section 2.1; Table 6,
Figure 6, Supplementary Tables S1 and S3).

All nine participants and both sessions are loaded with the default four-class motor-imagery paradigm of
MOABB, which band-pass filters the signals at 8-32 Hz and extracts the 4-s imagery interval
(22 channels, 250 Hz, 1001 samples). No trial is excluded. Expected: 9 participants, 5184 trials
(1296 per class). Labels follow the MOABB event order: 0 left hand, 1 right hand, 2 feet, 3 tongue.

    python export_bci2a_epochs.py [--out BCI_IV_2a]
Outputs: X_BCI_IV_2a.npy (N, 22, 1001), y_BCI_IV_2a.npy (N,), subject_ids_BCI_IV_2a.npy (N,)
"""
import argparse
import os

import numpy as np

LABELS = {"left_hand": 0, "right_hand": 1, "feet": 2, "tongue": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="BCI_IV_2a")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from moabb.paradigms import MotorImagery
    try:
        from moabb.datasets import BNCI2014_001 as Dataset
    except ImportError:                       # older MOABB versions
        from moabb.datasets import BNCI2014001 as Dataset
    ds = Dataset()
    X, labels, meta = MotorImagery(n_classes=4).get_data(dataset=ds, subjects=ds.subject_list)
    y = np.array([LABELS[str(l)] for l in labels], dtype=np.int64)
    g = meta["subject"].to_numpy().astype(np.int64)
    got = (len(np.unique(g)), len(y), *[int((y == k).sum()) for k in range(4)], X.shape[1], X.shape[2])
    print(f"{got[0]} participants, {got[1]} trials (per class {got[2:6]}), {got[6]} channels, {got[7]} samples")
    if got != (9, 5184, 1296, 1296, 1296, 1296, 22, 1001):
        print("[WARNING] differs from the data in the article (9 participants, 5184 trials, 22 channels, 1001 samples)")
    np.save(os.path.join(a.out, "X_BCI_IV_2a.npy"), X.astype("float32"))
    np.save(os.path.join(a.out, "y_BCI_IV_2a.npy"), y)
    np.save(os.path.join(a.out, "subject_ids_BCI_IV_2a.npy"), g)
    print(f"saved in {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
