# -*- coding: utf-8 -*-
"""
Figures 2-5 of the article (EEGMMIDB only), drawn from the result files of the analysis scripts:

    Figure 2  evaluation schemes in the block and interleaved designs, time-block pseudo-labels
              <res>/public_replication/results.csv                     (public_replication.py)
    Figure 3  ground-truth simulation and dose-response
              <res>/simulation/results.csv                             (simulate_fingerprints.py)
    Figure 4  data-calibrated simulation of the block design
              <res>/calibrated_simulation/results.csv, variance_components.csv   (calibrated_simulation.py --datasets eegmmidb)
    Figure 5  null-hypothesis experiments and simulated rejection rates
              <res>/null_tests/results.csv                             (null_tests.py --tasks mmidb_block,mmidb_interleaved --with-cross)
              <res>/null_tests_simulation/results.csv                  (null_tests_simulation.py, main run)

    python make_figures_jne.py [--res <results folder>] [--tiff plain|lzw|none]
Output: <res>/figures_jne/Figure2-Figure5 (.pdf, .png, .tif)
"""
import os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
W2 = 180 * MM
COL = {"random": "#0072B2", "time": "#E69F00", "cross": "#009E73", "trial": "#CC79A7", "grey": "#999999"}
TIFF = "plain"


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                         "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def panel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".pdf")); fig.savefig(os.path.join(out, name + ".png"), dpi=300)
    if TIFF != "none":
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if TIFF == "lzw" else {}
        fig.savefig(os.path.join(out, name + ".tif"), dpi=600, **kw)
    plt.close(fig); print(f"  {name} saved")


def bars(ax, vals, los, his, labels, colors, chance):
    x = np.arange(len(vals))
    ax.bar(x, vals, 0.65, color=colors)
    ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)], fmt="none",
                ecolor="black", elinewidth=0.7, capsize=2)
    ax.axhline(chance, ls="--", color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.02)


def figure2(res, out):
    p = pd.read_csv(os.path.join(res, "public_replication", "results.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 58 * MM), gridspec_kw={"width_ratios": [3, 4, 4]})
    for ax, design, schemes, title in (
            (axs[0], "A", ["random split", "time split", "cross-subject"], "Block design\n(eyes open vs eyes closed)"),
            (axs[1], "B", ["random split", "time split", "cross-subject", "trial-grouped (within participant)"],
             "Interleaved design\n(imagined left vs right fist)")):
        s = p[(p.design == design) & (~p.task.str.contains("pseudo|identification"))].set_index("scheme").loc[schemes]
        lab = {"random split": "Random\nsplit", "time split": "Time\nsplit", "cross-subject": "Cross-\nsubject",
               "trial-grouped (within participant)": "Trial-\ngrouped"}
        c = {"random split": COL["random"], "time split": COL["time"], "cross-subject": COL["cross"],
             "trial-grouped (within participant)": COL["trial"]}
        bars(ax, s.subj_mean, s.ci95_lo, s.ci95_hi, [lab[k] for k in schemes], [c[k] for k in schemes], 0.5)
        ax.set_title(title); ax.set_ylabel("Per-participant accuracy" if design == "A" else "")
    ax = axs[2]
    t = p[p.task.str.contains("pseudo")]
    groups = [("A", "eye_open", "Block:\nEO"), ("A", "eye_close", "Block:\nEC"),
              ("B", "left", "Interl.:\nleft"), ("B", "right", "Interl.:\nright")]
    x = np.arange(len(groups)); w = 0.38
    for j, (sch, col) in enumerate((("random split", COL["random"]), ("cross-subject", COL["cross"]))):
        s = [t[(t.design == d) & (t.task.str.contains(f"\\({c}\\)")) & (t.scheme == sch)].iloc[0] for d, c, _ in groups]
        v = np.array([r.subj_mean for r in s]); lo = np.array([r.ci95_lo for r in s]); hi = np.array([r.ci95_hi for r in s])
        ax.bar(x + (j - 0.5) * w, v, w, color=col, label="Random split" if j == 0 else "Cross-subject")
        ax.errorbar(x + (j - 0.5) * w, v, yerr=[v - lo, hi - v], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.5)
    ax.axhline(1 / 3, ls="--", color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([g[2] for g in groups]); ax.set_ylim(0, 1.02)
    ax.set_title("Time-block pseudo-labels\n(no task information)"); ax.legend(frameon=False, loc="upper right")
    for k, ax in enumerate(axs):
        panel(ax, "ABC"[k])
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "Figure2")


def figure3(res, out):
    s = pd.read_csv(os.path.join(res, "simulation", "results.csv"))
    sc = s[~s.scenario.str.startswith("dose")].reset_index(drop=True)
    dose = s[s.scenario.str.startswith("dose")].reset_index(drop=True)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axs[0]
    names = ["No nuisance,\nno task effect", "Recording\noffsets", "Slow\ndrift", "Offsets +\ndrift",
             "True effect,\nno nuisance", "True effect\n+ nuisance"]
    x = np.arange(len(sc)); w = 0.27
    for j, (k, lab, col) in enumerate((("a", "Random split", COL["random"]), ("b", "Time split", COL["time"]),
                                       ("c", "Cross-subject", COL["cross"]))):
        v, lo, hi = sc[f"{k}_mean"], sc[f"{k}_lo"], sc[f"{k}_hi"]
        ax.bar(x + (j - 1) * w, v, w, color=col, label=lab)
        ax.errorbar(x + (j - 1) * w, v, yerr=[v - lo, hi - v], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.2)
    ax.axhline(1 / 3, ls="--", color="black", lw=0.8)
    ax.axvspan(-0.5, 3.5, color="#f2f2f2", zorder=-1)
    ax.text(1.5, 1.0, "no task information", ha="center", fontsize=6.5, style="italic")
    ax.text(4.5, 1.0, "true task effect", ha="center", fontsize=6.5, style="italic")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.06); ax.set_xlim(-0.5, len(sc) - 0.5)
    ax.set_ylabel("Per-participant accuracy")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.set_title("Synthetic data with known ground truth (three classes)")
    ax = axs[1]
    for k, lab, col in (("a", "Random split", COL["random"]), ("c", "Cross-subject", COL["cross"])):
        ax.plot(dose.sd_recording, dose[f"{k}_mean"], "o-", color=col, ms=3, lw=1, label=lab)
        ax.fill_between(dose.sd_recording, dose[f"{k}_lo"], dose[f"{k}_hi"], color=col, alpha=0.25, lw=0)
    ax.axhline(1 / 3, ls="--", color="black", lw=0.8)
    ax.set_xlabel("SD of recording-specific offset"); ax.set_ylim(0, 1.02)
    ax.set_title("Dose-response, no task information"); ax.legend(frameon=False, loc="center right")
    for k, ax in enumerate(axs):
        panel(ax, "AB"[k])
    fig.tight_layout(w_pad=2)
    save(fig, out, "Figure3")


def figure4(res, out):
    r = pd.read_csv(os.path.join(res, "calibrated_simulation", "results.csv"))
    v = pd.read_csv(os.path.join(res, "calibrated_simulation", "variance_components.csv"))
    r = r[r.dataset == "eegmmidb"]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 62 * MM), gridspec_kw={"width_ratios": [1, 1.9, 2.1]})
    ax = axs[0]
    real = v[(v.source == "real") & (v.dataset == "eegmmidb")].iloc[0]
    comps = [("participant", "Participant", "#56B4E9"), ("recording", "Recording offset", "#D55E00"),
             ("slow_drift", "Slow drift", "#E69F00"), ("fast_noise", "Fast noise", "#BBBBBB")]
    bottom = 0.0
    for k, lab, col in comps:
        ax.bar([0], [real[k]], 0.6, bottom=bottom, color=col, label=lab); bottom += real[k]
    ax.set_xticks([0]); ax.set_xticklabels(["EEGMMIDB\nblock design*"]); ax.set_xlim(-0.6, 0.6); ax.set_ylim(0, 1.0)
    ax.set_ylabel("Share of feature variance"); ax.set_title("Variance\ncomponents")
    ax.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax = axs[1]
    sch = [("(a) random split", "Random"), ("(b) within-recording time split", "Time"), ("(c) cross-subject", "Cross-\nsubject")]
    realr = r[r.model == "real data"].iloc[0]
    cal = r[r.model.str.startswith("calibrated model")]
    for i, (k, lab) in enumerate(sch):
        ax.bar(i - 0.18, realr[k], 0.36, color=COL["grey"], label="Real data" if i == 0 else None)
        m = cal[k].mean()
        ax.bar(i + 0.18, m, 0.36, color=COL["random"], label="Calibrated model" if i == 0 else None)
        ax.errorbar(i + 0.18, m, yerr=[[m - cal[k].min()], [cal[k].max() - m]], fmt="none", ecolor="black",
                    elinewidth=0.7, capsize=1.5)
    ax.axhline(0.5, ls="--", color="grey", lw=0.8)
    ax.set_xticks(range(len(sch))); ax.set_xticklabels([s[1] for s in sch]); ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_ylabel("Per-participant accuracy")
    ax.set_title("Reproduction of\nobserved accuracy"); ax.legend(frameon=False, loc="upper center", ncol=2)
    ax = axs[2]
    models = [("real data", "Real\ndata", COL["grey"]), ("calibrated model", "Calib-\nrated", COL["random"]),
              ("- recording offsets", "No rec.\noffsets", "#56B4E9"), ("- slow drift", "No\ndrift", "#56B4E9"),
              ("- recording-specific (offsets + drift)", "No rec.\nspecific", "#56B4E9"),
              ("- participant offsets", "No\npartic.", "#56B4E9")]
    vals = [r[r.model.str.startswith(m)]["random - cross"].mean() for m, _, _ in models]
    x = np.arange(len(models))
    ax.bar(x, vals, 0.6, color=[m[2] for m in models])
    for xi, val in zip(x, vals):
        ax.text(xi, val + 0.003, f"{val:.3f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(x); ax.set_xticklabels([m[1] for m in models], fontsize=5.8)
    ax.set_ylabel("Random minus cross-subject accuracy"); ax.set_title("Ablation of the\ncalibrated model")
    for k, ax in enumerate(axs):
        panel(ax, "ABC"[k])
    fig.tight_layout(w_pad=1.8)
    save(fig, out, "Figure4")


def pfmt(p):
    return f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"


TASKS = [("mmidb_block", "Block design\n(EO vs EC)"), ("mmidb_interleaved", "Interleaved design\n(imagined left vs right)")]
TESTS = [("random + binomial", "Random split + binomial", "#999999", "s"),
         ("random + window permutation", "Random split + window permutation", "#E69F00", "D"),
         ("random + dependence-preserving", "Random split + dependence-preserving", "#0072B2", "o"),
         ("cross-subject + dependence-preserving", "Cross-subject + dependence-preserving", "#009E73", "^")]


def figure5(res, out):
    R = pd.read_csv(os.path.join(res, "null_tests", "results.csv")).set_index("task")
    S = pd.read_csv(os.path.join(res, "null_tests_simulation", "results.csv"))
    fig = plt.figure(figsize=(180 * MM, 125 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.65, wspace=0.25)
    axA, axB, axC = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    x = np.arange(len(TASKS))
    for i, (t, _) in enumerate(TASKS):
        r = R.loc[t]
        axA.plot([i - 0.15], [r.window_null_mean], "D", color="#E69F00", ms=4, label="Window-level null (mean)" if i == 0 else None)
        axA.errorbar([i + 0.15], [r.unit_null_mean], yerr=[[0], [r.unit_null_95pct - r.unit_null_mean]], fmt="o",
                     color="#0072B2", ms=4, capsize=2, label="Dependence-preserving null\n(mean, 95th percentile)" if i == 0 else None)
        axA.plot([i], [r.observed_random_split], "_", color="black", ms=14, mew=2, label="Observed" if i == 0 else None)
        axA.text(i, 1.035, pfmt(r.unit_perm_p), ha="center", fontsize=6, color="#0072B2")
        axB.plot([i + 0.12], [r.cross_unit_null_mean], "o", color="#009E73", ms=4,
                 label="Dependence-preserving null (mean)" if i == 0 else None)
        axB.plot([i], [r.observed_cross_subject], "_", color="black", ms=14, mew=2, label="Observed" if i == 0 else None)
        axB.text(i, 1.035, pfmt(r.cross_unit_perm_p), ha="center", fontsize=6, color="#009E73")
    for ax, title in ((axA, "Random split"), (axB, "Cross-subject evaluation")):
        ax.set_xticks(x); ax.set_xticklabels([t[1] for t in TASKS]); ax.set_ylim(0.4, 1.08); ax.axhline(0.5, ls="--", color="grey", lw=0.7)
        ax.set_xlim(-0.6, len(TASKS) - 0.4)
        ax.set_ylabel("Per-participant accuracy"); ax.set_title(title, pad=14)
    axA.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.08, 0.92), fontsize=5.8)
    axB.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.12, 0.92), fontsize=5.8)
    scen = list(dict.fromkeys(S.scenario))
    short = {"a": "a: no effect,\nno nuisance", "b": "b: no effect,\nnuisance", "c": "c: effect,\nno nuisance",
             "d": "d: effect,\nnuisance", "e": "e: no effect, nuis.,\norder (fixed)",
             "f": "f: no effect, nuis.,\norder (counterbal.)"}
    w = 0.19
    for j, (t, tl, col, mk) in enumerate(TESTS):
        sub = S[S.test == t].set_index("scenario").loc[scen]
        xs = np.arange(len(scen)) + (j - 1.5) * w
        axC.errorbar(xs, sub.rejection_rate, yerr=[sub.rejection_rate - sub.ci95_lo, sub.ci95_hi - sub.rejection_rate],
                     fmt=mk, color=col, ms=4, capsize=1.5, elinewidth=0.8, label=tl)
    axC.axhline(0.04, ls="--", color="black", lw=0.8)
    axC.text(-0.45, 0.06, "0.04", fontsize=6, ha="left")
    for k, s in enumerate(scen):
        if s[0] in "cd":
            axC.axvspan(k - 0.5, k + 0.5, color="#f2f2f2", zorder=-1)
    axC.set_xticks(np.arange(len(scen))); axC.set_xticklabels([short[s[0]] for s in scen], fontsize=6)
    axC.set_xlim(-0.5, len(scen) - 0.5); axC.set_ylim(-0.03, 1.05)
    axC.set_ylabel("Rejection rate (α = 0.05)")
    axC.set_title("Simulation: type I error (a, b), rejection rate (e, f), power (shaded c, d); 40 datasets per scenario")
    axC.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    for ax, s in ((axA, "A"), (axB, "B"), (axC, "C")):
        panel(ax, s)
    save(fig, out, "Figure5")


def default_res():
    try:
        import eeg_analysis as EA
        return EA.OUT_DIR_BASE
    except Exception:
        return os.environ.get("EEG_OUTPUT_DIR", "analysis_output")


NEEDED = {"figure2": [("public_replication", "results.csv")], "figure3": [("simulation", "results.csv")],
          "figure4": [("calibrated_simulation", "results.csv"), ("calibrated_simulation", "variance_components.csv")],
          "figure5": [("null_tests", "results.csv"), ("null_tests_simulation", "results.csv")]}


def main():
    global TIFF
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=default_res(), help="analysis output folder (default: the one set in eeg_analysis.py)")
    ap.add_argument("--tiff", choices=["plain", "lzw", "none"], default="plain")
    a = ap.parse_args()
    TIFF = a.tiff
    style()
    out = os.path.join(a.res, "figures_jne")
    print(f"Results folder: {a.res}\nFigures -> {out}")
    for f in (figure2, figure3, figure4, figure5):
        miss = [os.path.join(a.res, *p) for p in NEEDED[f.__name__] if not os.path.exists(os.path.join(a.res, *p))]
        if miss:
            print(f"  [SKIP] {f.__name__}: not found: {', '.join(miss)}"); continue
        f(a.res, out)


if __name__ == "__main__":
    main()
