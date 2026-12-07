Version 2.0.0 accompanies the manuscript submitted to Journal of Neural Engineering.

- Public data only (PhysioNet EEGMMIDB, BCI Competition IV-2a). Scripts that served only the in-house cohort have been removed; no result in the manuscript uses in-house data.
- Added: run-grouped split (`rf_run_heldout.py`), random forest with the networks' trial-grouped split (`rf_pooled_trial.py`, `check_folds.py`), restricted permutations (`restricted_permutation.py`), parallel-tie check (`check_parallel_ties.py`), deep networks under the evaluation schemes (`dl_eval_schemes.py`), network definitions and repeated participant-wise comparison (`eeg_networks.py`), single-split benchmark (`train_public_benchmark.py`), partition x initialisation comparison including a standard EEGNet-8,2 (`deep_network_comparison.py`) and Figure 6 (`make_figure6.py`).
- README maps every script to the tables and figures of the current manuscript.
