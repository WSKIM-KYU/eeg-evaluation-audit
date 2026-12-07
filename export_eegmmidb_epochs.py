# -*- coding: utf-8 -*-
"""
Three-class EEGMMIDB epochs for the deep-network comparisons (article section 2.1; Table 6, Figure 6,
Supplementary Tables S1-S3). Extraction rules are those used for the article:

  participants S001-S050
  class 0: eyes-open baseline (R01), 0-60 s, non-overlapping 4-s epochs
  class 1: eyes-closed baseline (R02), 0-60 s, non-overlapping 4-s epochs
  class 2: executed both-fist movement (R05, T1 events), 4 s from event onset (first 640 samples)
  64 channels, 160 Hz, no filtering (the training scripts filter and z-score)

A participant whose runs cannot be processed (e.g. a baseline shorter than 60 s) is skipped, and movement
events that extend beyond the end of the recording are dropped. Expected: 49 participants, 1832 epochs
(735 / 735 / 362).

    python export_eegmmidb_epochs.py [--out PhysioNet]
Outputs: X_PhysioNet_50.npy (N, 64, 640), y_PhysioNet_50.npy (N,), subject_ids_PhysioNet.npy (N,)
"""
import argparse
import os

import mne
import numpy as np
from mne.datasets import eegbci
from mne.io import read_raw_edf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="PhysioNet", help="output folder (also used for the MNE download)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mne.set_config("MNE_DATASETS_EEGBCI_PATH", a.out)

    X_list, y_list, subj_list = [], [], []
    for subj in range(1, 51):
        print(f"S{subj:03d}", flush=True)
        try:
            raws = [read_raw_edf(f, preload=True, verbose=False) for f in eegbci.load_data(subj, [1, 2, 5])]

            for label, raw in ((0, raws[0]), (1, raws[1])):          # eyes open, eyes closed
                ep = mne.make_fixed_length_epochs(raw.copy().crop(tmax=60), duration=4.0, preload=True, verbose=False)
                d = ep.get_data()
                X_list.append(d); y_list.append(np.full(len(d), label)); subj_list.append(np.full(len(d), subj))

            raw_motor = raws[2]                                        # executed both-fist movement
            events, _ = mne.events_from_annotations(raw_motor, verbose=False)
            t1 = events[events[:, 2] == 2]                             # T0 -> 1, T1 -> 2, T2 -> 3
            if len(t1) > 0:
                ep = mne.Epochs(raw_motor, t1, tmin=0, tmax=4.0, baseline=None, preload=True, verbose=False)
                d = ep.get_data()[:, :, :640]
                if len(d) != len(t1):
                    print(f"  S{subj:03d}: {len(t1) - len(d)} movement event(s) beyond the end of the recording dropped")
                X_list.append(d); y_list.append(np.full(len(d), 2)); subj_list.append(np.full(len(d), subj))
        except Exception as e:
            print(f"  S{subj:03d} skipped: {e}")

    X = np.concatenate(X_list); y = np.concatenate(y_list); g = np.concatenate(subj_list)
    assert len(X) == len(y) == len(g)
    got = (len(np.unique(g)), len(y), *[int((y == k).sum()) for k in range(3)])
    print(f"{got[0]} participants, {got[1]} epochs ({got[2]} / {got[3]} / {got[4]}), X {X.shape}")
    if got != (49, 1832, 735, 735, 362):
        print("[WARNING] differs from the data in the article (49 participants, 1832 epochs: 735 / 735 / 362)")
    np.save(os.path.join(a.out, "X_PhysioNet_50.npy"), X.astype("float32"))
    np.save(os.path.join(a.out, "y_PhysioNet_50.npy"), y.astype("int64"))
    np.save(os.path.join(a.out, "subject_ids_PhysioNet.npy"), g.astype("int64"))
    print(f"saved in {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
