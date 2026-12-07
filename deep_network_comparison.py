# -*- coding: utf-8 -*-
"""
Deep-network comparison on EEGMMIDB (eyes open / eyes closed / movement, 49 participants):
participant partition x weight initialisation (article section 3.7, Supplementary Results S4 and Table S5).

Design (fixed before the results were seen)
  - Data: S001-S050; the first 60 s of eyes open (R01) and eyes closed (R02) as 15 non-overlapping 4-s epochs each,
    and 4 s from the onset of each actual both-fist movement event (R05, T1). Participants whose baseline
    recordings are shorter than 60 s are excluded. Expected: 49 participants, 1832 epochs (735 / 735 / 362);
    the script stops otherwise.
  - Preprocessing (identical for all runs): 4-40 Hz 4th-order Butterworth (SOS, zero-phase) within each epoch,
    per-channel z-score. 64 channels, 640 samples.
  - Factors: 5 participant 5-fold assignments (partition seeds 0-4) x 3 initialisation seeds (0-2) x 4 models:
    conformer (EEG-Conformer as described in the article), cnn_only (same network without the transformer),
    eegnet (EEGNet variant without the pointwise convolution) and eegnet_std (EEGNet-8,2: separable convolution =
    depthwise + 1x1 pointwise, max-norm constraint, dropout 0.25).
    The training seed is 1000 + initialisation seed for every partition and fold.
    Training: Adam 1e-3, weight decay 1e-3, step decay (30 epochs, 0.5), 100 epochs, batch 64, no validation or early stopping.
  - Aggregation: mean of per-participant accuracies; accuracy pooled over test epochs is also reported.

Usage
  python deep_network_comparison.py --estimate     # time estimate
  python deep_network_comparison.py                # full run (resumable)
  python deep_network_comparison.py --summarize    # summary from the saved results
  python deep_network_comparison.py --quick        # 8 participants, 2 epochs: smoke test only
Outputs: exp2_results.csv, exp2_summary.txt, data cache eegmmidb_3class_v2.npz
Requires: numpy, scipy, scikit-learn, mne, torch
"""
import argparse, csv, hashlib, json, os, sys, time
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import KFold



# ---------------- preprocessing, folds and models ----------------
def zscore(X):
    m = X.mean(-1, keepdims=True)
    s = X.std(-1, keepdims=True) + 1e-8
    return ((X - m) / s).astype(np.float32)


def bandlimit(X, lo, hi, fs, chunk=1000):
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    out = np.empty_like(X)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = sosfiltfilt(sos, X[i:i + chunk].astype(np.float64), axis=-1).astype(np.float32)
    return zscore(out)


def kernels(c):
    # kernel_mode "samples": temporal kernel 25 (padding 12), pooling 75 with stride 15
    return 25, 12, 75, 15


def participant_folds(participants, n_folds, seed):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [set(participants[te].tolist()) for _, te in kf.split(participants)]


def build_torch():
    import torch
    import torch.nn as nn

    class PosEnc(nn.Module):
        def forward(self, x):  # (B, T, d)
            _, T, d = x.shape
            pos = torch.arange(T, device=x.device, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d, 2, device=x.device, dtype=torch.float32) * (-np.log(10000.0) / d))
            pe = torch.zeros(T, d, device=x.device)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            return x + pe.unsqueeze(0)

    class Conformer(nn.Module):
        def __init__(self, n_classes, chans, samples, c, d_model=40, nhead=4):
            super().__init__()
            kt, pad, kp, sp = kernels(c)
            self.use_t, self.use_pe = c["transformer"], c["pe"]
            self.cnn = nn.Sequential(
                nn.Conv2d(1, d_model, (1, kt), padding=(0, pad), bias=False),
                nn.Conv2d(d_model, d_model, (chans, 1), bias=False),
                nn.BatchNorm2d(d_model), nn.ELU(),
                nn.AvgPool2d((1, kp), stride=(1, sp)), nn.Dropout(0.5))
            with torch.no_grad():
                seq = self.cnn(torch.zeros(1, 1, chans, samples)).shape[-1]
            if self.use_t:
                layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
                                                   dropout=0.5, activation="gelu", batch_first=True)
                self.transformer = nn.TransformerEncoder(layer, num_layers=1)
            if self.use_pe:
                self.pe = PosEnc()
            self.fc1 = nn.Linear(seq * d_model, 32)
            self.act, self.drop = nn.ELU(), nn.Dropout(0.5)
            self.fc2 = nn.Linear(32, n_classes)

        def forward(self, x):
            x = self.cnn(x).squeeze(2).permute(0, 2, 1)
            if self.use_t:
                if self.use_pe:
                    x = self.pe(x)
                x = self.transformer(x)
            x = x.reshape(x.size(0), -1)
            return self.fc2(self.drop(self.act(self.fc1(x))))

    class EEGNet(nn.Module):
        def __init__(self, n_classes, chans, samples):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(1, 16, (1, 64), padding=(0, 32), bias=False), nn.BatchNorm2d(16),
                nn.Conv2d(16, 32, (chans, 1), groups=16, bias=False), nn.BatchNorm2d(32),
                nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
                nn.Conv2d(32, 32, (1, 16), padding=(0, 8), groups=32, bias=False), nn.BatchNorm2d(32),
                nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.5))
            with torch.no_grad():
                d = int(np.prod(self.f(torch.zeros(1, 1, chans, samples)).shape[1:]))
            self.cls = nn.Linear(d, n_classes)

        def forward(self, x):
            x = self.f(x)
            return self.cls(x.reshape(x.size(0), -1))

    return torch, nn, Conformer, EEGNet


def train_eval(Xtr, ytr, Xte, c, seed, epochs, device, T, n_classes=3):
    torch, nn, Conformer, EEGNet = T
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # avoid the NumPy C-API (from_numpy, .numpy()) so that NumPy 2.x works with older PyTorch builds
    def tt(a, dtype):
        a = np.ascontiguousarray(a)
        return torch.frombuffer(a, dtype=dtype).reshape(a.shape)

    chans, samples = Xtr.shape[1], Xtr.shape[2]
    model = (EEGNet(n_classes, chans, samples) if c["model"] == "eegnet" else Conformer(n_classes, chans, samples, c)).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(tt(Xtr, torch.float32).unsqueeze(1), tt(ytr, torch.int64)),
                        batch_size=64, shuffle=True, generator=gen)
    lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            lossf(model(xb), yb).backward()
            opt.step()
        sch.step()
    model.eval()
    preds = []
    te = tt(Xte, torch.float32).unsqueeze(1)
    with torch.no_grad():
        for i in range(0, len(te), 256):
            preds.extend(model(te[i:i + 256].to(device)).argmax(1).cpu().tolist())
    return np.array(preds, dtype=np.int64)


# ---------------- result store and helpers ----------------
def data_hash(*arrays):
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


class Store:
    """CSV results + list of completed units (.done) + configuration (.json).
    A unit (e.g. one fold of one condition) is marked complete only after all its rows are written.
    On restart, rows of incomplete units are discarded; the run stops if the data or configuration differ."""

    def __init__(self, path, header, key_cols, config):
        self.path, self.header, self.key_cols = path, header, key_cols
        self.done_path = os.path.splitext(path)[0] + ".done"
        cfg_path = os.path.splitext(path)[0] + "_config.json"
        if os.path.exists(cfg_path):
            old = json.load(open(cfg_path, encoding="utf-8"))
            diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
            if diff:
                raise SystemExit(f"[STOP] Data or configuration differ from the existing results ({path}): {diff}\nMove the existing results or use another --out name.")
        elif os.path.exists(path):
            raise SystemExit(f"[STOP] {path} exists but its configuration file does not. Move the results file and run again.")
        else:
            json.dump(config, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        self.done = set()
        if os.path.exists(self.done_path):
            with open(self.done_path, encoding="utf-8") as f:
                self.done = {tuple(json.loads(l)) for l in f if l.strip()}
        rows = []
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if tuple(r[k] for k in key_cols) in self.done]
        with open(path, "w", newline="", encoding="utf-8") as f:   # rewrite without rows of incomplete units
            w = csv.DictWriter(f, fieldnames=header); w.writeheader(); w.writerows(rows)

    def has(self, key):
        return tuple(str(k) for k in key) in self.done

    def add(self, key, rows):
        key = tuple(str(k) for k in key)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows); f.flush(); os.fsync(f.fileno())
        with open(self.done_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(list(key)) + "\n"); f.flush(); os.fsync(f.fileno())
        self.done.add(key)

    def rows(self):
        with open(self.path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def require_complete(self, expected_keys):
        miss = [k for k in expected_keys if tuple(str(x) for x in k) not in self.done]
        if miss:
            raise SystemExit(f"[CANNOT SUMMARISE] {len(miss)} units are incomplete (e.g. {miss[:3]}). Rerun the same command to continue.")


def boot_ci(v, rng, n_boot=5000):
    v = np.asarray(v, float)
    b = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt_ci(v, rng, sign=False):
    m, lo, hi = boot_ci(v, rng)
    f = "+.4f" if sign else ".4f"
    return f"{m:{f}} [{lo:{f}}, {hi:{f}}]"


class Timer:
    def __init__(self): self.t = time.time()
    def lap(self):
        d = time.time() - self.t; self.t = time.time(); return d


def hms(sec):
    sec = float(sec)
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.1f} min"


# ---------------- experiment ----------------
FS, LEN = 160, 640
MODELS = {
    "conformer": dict(model="conformer", transformer=True, pe=False, kernel_mode="samples"),
    "cnn_only": dict(model="conformer", transformer=False, pe=False, kernel_mode="samples"),
    "eegnet": dict(model="eegnet", transformer=False, pe=False, kernel_mode="samples"),
    "eegnet_std": dict(model="eegnet", transformer=False, pe=False, kernel_mode="samples"),
}
CONTRASTS = [("conformer", "cnn_only"), ("conformer", "eegnet"), ("conformer", "eegnet_std")]
HEADER = ["model", "partition", "init", "fold", "participant", "n", "correct"]
KEYS = ["model", "partition", "init", "fold"]


def load_raw(subject, run, mne_path):
    import mne
    from mne.datasets import eegbci
    path = eegbci.load_data(subject, [run], path=mne_path, update_path=False, verbose="ERROR")[0]
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if abs(raw.info["sfreq"] - FS) > 1e-6:
        raise SystemExit(f"S{subject:03d} R{run:02d}: sampling rate {raw.info['sfreq']} Hz (not 160 Hz)")
    ann = [(float(o), str(s)) for o, s in zip(raw.annotations.onset, raw.annotations.description)]
    return raw.get_data().astype(np.float32), ann


def build(mne_path, subjects, loader=load_raw):
    X, y, g, notes = [], [], [], []
    for s in subjects:
        eo, _ = loader(s, 1, mne_path); ec, _ = loader(s, 2, mne_path); mv, ann = loader(s, 5, mne_path)
        if eo.shape[1] < 15 * LEN + 1 or ec.shape[1] < 15 * LEN + 1:      # the 0-60 s segment (endpoint included, 9601 samples) must exist
            notes.append(f"S{s:03d} excluded: baseline recording shorter than 60 s (R01 {eo.shape[1] / FS:.1f}s, R02 {ec.shape[1] / FS:.1f}s)"); continue
        for lab, rec in ((0, eo), (1, ec)):
            for i in range(15):
                X.append(rec[:, i * LEN:(i + 1) * LEN]); y.append(lab); g.append(s)
        for onset, desc in ann:
            if desc != "T1": continue
            i0 = int(round(onset * FS))
            if i0 + LEN + 1 > mv.shape[1]:                                # the 0-4 s segment (endpoint included, 641 samples) must exist
                notes.append(f"S{s:03d}: one movement event beyond the end of the recording excluded"); continue
            X.append(mv[:, i0:i0 + LEN]); y.append(2); g.append(s)
        print(f"  S{s:03d} done, cumulative epochs {len(X)}", flush=True)
    X = bandlimit(np.stack(X).astype(np.float32), 4, 40, fs=FS)       # 4th-order SOS zero-phase + per-channel z-score
    return dict(X=X, y=np.array(y, np.int64), g=np.array(g)), notes


def get_data(a, loader=load_raw):
    cache = "eegmmidb_3class_quick_v2.npz" if a.quick else a.cache
    if os.path.exists(cache):
        D = dict(np.load(cache))
    else:
        D, notes = build(a.mne_path, list(range(1, 9 if a.quick else 51)), loader)
        for n in notes: print("  [NOTE]", n)
        with open(os.path.splitext(cache)[0] + "_notes.txt", "w", encoding="utf-8") as f: f.write("\n".join(notes) + "\n")
        np.savez(cache, **D)
    got = (len(np.unique(D["g"])), len(D["y"]), *[int((D["y"] == k).sum()) for k in range(3)])
    print(f"[INFO] {got[0]} participants, {got[1]} epochs (eyes open {got[2]}, eyes closed {got[3]}, movement {got[4]}), input {D['X'].shape[1:]}")
    if not a.quick and got != (49, 1832, 735, 735, 362):
        raise SystemExit(f"[STOP] Data differ from those in the article (49 participants, 1832 epochs: 735/735/362): {got}. See the [NOTE] lines above.")
    return D


def make_train_fn(device_arg):
    T = build_torch()
    torch, nn, Conformer, EEGNetVar = T
    device = device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")

    class EEGNetStd(nn.Module):
        """EEGNet-8,2 (Lawhern et al. 2018): temporal conv -> depthwise spatial conv -> separable conv (depthwise + 1x1 pointwise)."""
        def __init__(self, n_classes, chans, samples, F1=8, Dm=2, F2=16, drop=0.25):
            super().__init__()
            k1 = FS // 2
            self.temporal = nn.Sequential(nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1))
            self.spatial = nn.Conv2d(F1, F1 * Dm, (chans, 1), groups=F1, bias=False)
            self.block1 = nn.Sequential(nn.BatchNorm2d(F1 * Dm), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop))
            self.block2 = nn.Sequential(
                nn.Conv2d(F1 * Dm, F1 * Dm, (1, 16), padding=(0, 8), groups=F1 * Dm, bias=False),   # depthwise
                nn.Conv2d(F1 * Dm, F2, (1, 1), bias=False),                                          # pointwise
                nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop))
            with torch.no_grad():
                d = int(np.prod(self.block2(self.block1(self.spatial(self.temporal(torch.zeros(1, 1, chans, samples))))).shape[1:]))
            self.cls = nn.Linear(d, n_classes)

        def forward(self, x):
            if self.training:                       # max-norm constraint (spatial filters 1.0, classifier 0.25)
                with torch.no_grad():
                    self.spatial.weight.copy_(torch.renorm(self.spatial.weight, 2, 0, 1.0))
                    self.cls.weight.copy_(torch.renorm(self.cls.weight, 2, 0, 0.25))
            x = self.block2(self.block1(self.spatial(self.temporal(x))))
            return self.cls(x.reshape(x.size(0), -1))

    def fn(Xtr, ytr, Xte, model, seed, epochs):
        Tm = (torch, nn, Conformer, EEGNetStd if model == "eegnet_std" else EEGNetVar)
        return train_eval(Xtr, ytr, Xte, MODELS[model], seed, epochs, device, Tm, n_classes=3)
    return fn


def plan(a):
    return [(m, p, i, k) for p in a.partitions for k in range(5) for i in a.inits for m in a.models]


def run(a, train_fn=None, loader=load_raw):
    D = get_data(a, loader)
    ps = np.unique(D["g"])
    cfg = dict(data=data_hash(D["y"], D["g"], D["X"][::37]), n_epochs=int(len(D["y"])), n_participants=int(len(ps)),
               epochs=a.epochs, quick=bool(a.quick), preprocessing="4-40 Hz 4th-order SOS zero-phase within epoch; z-score per channel",
               seeds="train seed = 1000 + init (same for all partitions and folds)")
    st = Store(a.out, HEADER, KEYS, cfg)
    train_fn = train_fn or make_train_fn(a.device)
    T = Timer()
    for m, p, i, k in plan(a):
        if st.has((m, p, i, k)): continue
        te_set = participant_folds(ps, 5, p)[k]
        te = np.isin(D["g"], list(te_set)); tr = ~te
        assert not set(D["g"][tr]) & set(D["g"][te])
        pred = train_fn(D["X"][tr], D["y"][tr], D["X"][te], m, 1000 + i, a.epochs)
        ok = pred == D["y"][te]; gt = D["g"][te]
        st.add((m, p, i, k), [[m, p, i, k, f"S{int(s):03d}", int((gt == s).sum()), int(ok[gt == s].sum())] for s in np.unique(gt)])
        print(f"{m:10s} partition {p} fold {k} init {i}: train {int(tr.sum())} test {int(te.sum())} accuracy {ok.mean():.4f} ({hms(T.lap())})", flush=True)
    summarize(a, st)


def summarize(a, st=None):
    import csv
    from scipy import stats
    if st is None:
        with open(a.out, newline="", encoding="utf-8") as f: R = list(csv.DictReader(f))
        done = {tuple(r[k] for k in KEYS) for r in R}
        miss = [k for k in plan(a) if tuple(str(x) for x in k) not in done]
        if miss: raise SystemExit(f"[CANNOT SUMMARISE] {len(miss)} incomplete units (e.g. {miss[:3]})")
    else:
        st.require_complete(plan(a)); R = st.rows()
    P, I = [str(x) for x in a.partitions], [str(x) for x in a.inits]
    parts = sorted({r["participant"] for r in R})
    acc = {}                                           # (model, partition, init) -> {participant: (n, correct)}
    fold_of = {}
    for r in R:
        acc.setdefault((r["model"], r["partition"], r["init"]), {})[r["participant"]] = (int(r["n"]), int(r["correct"]))
        fold_of[(r["partition"], r["participant"])] = r["fold"]
    pa = lambda m, p, i: np.array([acc[(m, p, i)][s][1] / acc[(m, p, i)][s][0] for s in parts])
    rng = np.random.default_rng(0)
    L = [f"Deep-network comparison: partition x initialisation ({len(parts)} participants, {len(P)} partitions x {len(I)} initialisations, common preprocessing and aggregation)", "",
         "(1) Accuracy by model: mean of per-participant accuracies [participant bootstrap 95% CI] / accuracy pooled over test epochs"]
    for m in a.models:
        v = np.mean([pa(m, p, i) for p in P for i in I], axis=0)
        pooled = np.mean([sum(c for _, c in acc[(m, p, i)].values()) / sum(n for n, _ in acc[(m, p, i)].values()) for p in P for i in I])
        L.append(f"  {m:10s} {fmt_ci(v, rng)} / {pooled:.4f}")
    for x, y in CONTRASTS:
        if x not in a.models or y not in a.models: continue
        G = np.array([[(pa(x, p, i) - pa(y, p, i)).mean() for i in I] for p in P])        # partition x initialisation
        L += ["", f"(2) Contrast {x} - {y}: difference in mean participant accuracy (rows = partitions, columns = initialisations)"]
        for p, row in zip(P, G): L.append(f"  partition {p}: " + "  ".join(f"{v:+.4f}" for v in row) + f"   | row mean {row.mean():+.4f}")
        L.append("  column mean: " + "  ".join(f"{v:+.4f}" for v in G.mean(0)) + f"   | overall {G.mean():+.4f}")
        res = G - G.mean(1, keepdims=True) - G.mean(0, keepdims=True) + G.mean()
        dof = max((len(P) - 1) * (len(I) - 1), 1)
        L.append(f"(3) Variation: SD between partitions {G.mean(1).std(ddof=1):.4f} (after averaging initialisations), SD between initialisations {G.mean(0).std(ddof=1):.4f} (after averaging partitions), "
                 f"residual SD {np.sqrt((res ** 2).sum() / dof):.4f}; range {G.min():+.4f} to {G.max():+.4f}, positive {int((G > 0).sum())}/{G.size}")
        single = []
        for p in P:
            for k in sorted({fold_of[(p, s)] for s in parts}):
                idx = [j for j, s in enumerate(parts) if fold_of[(p, s)] == k]
                for i in I: single.append((pa(x, p, i) - pa(y, p, i))[idx].mean())
        single = np.array(single)
        L.append(f"(4) Single splits (one fold x one initialisation), n = {len(single)}: median {np.median(single):+.4f}, range {single.min():+.4f} to {single.max():+.4f}, "
                 f"2.5-97.5 percentiles {np.percentile(single, 2.5):+.4f} to {np.percentile(single, 97.5):+.4f}, positive {int((single > 0).sum())}/{len(single)}")
        d = np.mean([pa(x, p, i) - pa(y, p, i) for p in P for i in I], axis=0)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); t, pv = stats.ttest_1samp(d, 0)
        L.append(f"(5) Participant level: {d.mean():+.4f} (95% CI {d.mean() - h:+.4f} to {d.mean() + h:+.4f}), t({len(d) - 1}) = {t:.2f}, p = {pv:.3f}, "
                 f"Wilcoxon p = {stats.wilcoxon(d).pvalue:.3f}, participants with higher {x} {int((d > 0).sum())}/{len(d)}")
    L += ["", "Notes:",
          "- Training runs reuse the same participants and overlapping training data, so they are not independent observations; no test uses the number of runs as the sample size.",
          "- The SDs in (3) describe variation at different levels; comparing their sizes alone does not establish which factor dominates.",
          "- (5) is an approximation that does not model the dependence between participants who share a fold model.",
          "- All models were trained with the same fold assignment, preprocessing and training settings (epochs, optimiser)."]
    txt = "\n".join(L); print(txt)
    with open(os.path.splitext(a.out)[0].replace("_results", "") + "_summary.txt", "w", encoding="utf-8") as f: f.write(txt + "\n")


def estimate(a):
    D = get_data(a); ps = np.unique(D["g"]); fn = make_train_fn(a.device)
    te = np.isin(D["g"], list(participant_folds(ps, 5, 0)[0])); T = Timer(); total = 0
    n = len(a.partitions) * 5 * len(a.inits)
    for m in a.models:
        fn(D["X"][~te][:256], D["y"][~te][:256], D["X"][te], m, 0, 1)             # warm-up (excluded from timing)
        T.lap(); fn(D["X"][~te], D["y"][~te], D["X"][te], m, 0, 2); t2 = T.lap()
        fn(D["X"][~te], D["y"][~te], D["X"][te], m, 0, 4); t4 = T.lap()
        per = (t4 - t2) / 2; one = max(t2 - 2 * per, 0) + per * a.epochs
        print(f"[estimate] {m}: {per:.1f} s per epoch, one training {hms(one)} x {n} = {hms(one * n)}"); total += one * n
    print(f"[estimate] total {hms(total)}")
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mne_path", default=None)
    ap.add_argument("--cache", default="eegmmidb_3class_v2.npz")
    ap.add_argument("--out", default="exp2_results.csv")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--partitions", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--inits", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.quick: a.out, a.partitions, a.inits, a.epochs = "exp2_quick.csv", [0, 1], [0, 1], 2
    if a.estimate: estimate(a)
    elif a.summarize: summarize(a)
    else: run(a)
