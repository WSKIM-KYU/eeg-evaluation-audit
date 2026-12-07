# -*- coding: utf-8 -*-
"""
Networks, training and repeated participant-wise evaluation for the public datasets
(EEG-Conformer, CNN-only variant, EEGNet variant, standard EEGNet-8,2).

Used in two ways:
  1) as a module by dl_eval_schemes.py (models and training; `import eeg_networks as ar`);
  2) as a script for the repeated participant-wise comparison on EEGMMIDB and BCI Competition IV-2a
     (article section 3.7, Table 6, Figure 6, Supplementary Tables S2-S3):
       python eeg_networks.py --X X.npy --y y.npy --groups groups.npy --experiments public --fs0 160 --out eegmmidb_repeated.csv
       python eeg_networks.py --X X.npy --y y.npy --groups groups.npy --experiments public --fs0 250 --n_folds 9 --out bci2a_loso.csv
     X: (N, channels, samples) epochs, y: integer labels, groups: participant IDs.
     Add --prefilter if X has not yet been band-pass filtered (4-40 Hz, epoch-wise) and z-scored.
     Each (configuration, seed, fold) is appended to the CSV as soon as it finishes; rerunning the same
     command skips completed folds and retrains incompletely recorded folds.

Training (identical for every network): Adam (lr 1e-3, weight decay 1e-3), StepLR(30, 0.5), 100 epochs,
batch 64, no validation set or early stopping. Seeds 0-4 (partition seed s; training seed 1000 * s + fold).
Output: one row per participant and fold (accuracy, per-class counts, 3 x 3 confusion matrix).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.model_selection import KFold

FS0 = 160   # input sampling rate; set with --fs0 when run as a script


def make_configs(experiment, args):
    if experiment == "public":
        return [cfg("pub_conformer", channels="all"),
                cfg("pub_cnn_only", channels="all", transformer=False),
                cfg("pub_eegnet", channels="all", model="eegnet", transformer=False),
                cfg("pub_eegnet_std", channels="all", model="eegnet_std", transformer=False)]
    raise SystemExit(f"unknown experiment: {experiment}")


def cfg(name, **kw):
    base = dict(name=name, channels="eeg", transformer=True, pe=False, model="conformer",
                band=None, fs=None, kernel_mode="samples", window_s=4, exclude=None)
    base.update(kw)
    return base


def fs_of(c):
    return c["fs"] or FS0


def zscore(X):
    m = X.mean(-1, keepdims=True)
    s = X.std(-1, keepdims=True) + 1e-8
    return ((X - m) / s).astype(np.float32)


def select_channels(X, c):
    # public datasets: every channel of the input is used
    if c["channels"] != "all" or c["exclude"]:
        raise SystemExit("[ERROR] only channels='all' without exclusions is supported in this module")
    return X


def bandlimit(X, lo, hi, fs=None, chunk=1000):
    fs = fs or FS0
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    out = np.empty_like(X)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = sosfiltfilt(sos, X[i:i + chunk].astype(np.float64), axis=-1).astype(np.float32)
    return zscore(out)


def resample(X, fs_out, chunk=1000):
    if fs_out == FS0:
        return X
    factor = FS0 // fs_out
    out = [resample_poly(X[i:i + chunk].astype(np.float64), 1, factor, axis=-1).astype(np.float32)
           for i in range(0, len(X), chunk)]
    return zscore(np.concatenate(out))


def make_windows(X, y, g, window_s, fs):
    w = int(window_s * fs)
    n, ch, T = X.shape
    k = T // w
    if k <= 1:
        return X, y, g
    Xw = X[:, :, :k * w].reshape(n, ch, k, w).transpose(0, 2, 1, 3).reshape(n * k, ch, w)
    return zscore(Xw), np.repeat(y, k), np.repeat(g, k)


def prepare(X, y, g, c):
    Xc = select_channels(X, c)
    if c["band"] is not None:
        Xc = bandlimit(Xc, *c["band"])
    Xc = resample(Xc, fs_of(c))
    Xc, yc, gc = make_windows(Xc, y, g, c["window_s"], fs_of(c))
    return np.ascontiguousarray(Xc), yc, gc


def kernels(c):
    if c["kernel_mode"] == "samples":
        return 25, 12, 75, 15
    s = fs_of(c) / FS0
    kt = max(3, int(round(25 * s)))
    return kt, kt // 2, max(3, int(round(75 * s))), max(1, int(round(15 * s)))


def n_tokens(T, c):
    _, _, kp, sp = kernels(c)
    return (T - kp) // sp + 1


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

    class EEGNetStd(nn.Module):
        """Standard EEGNet-8,2 (Lawhern et al. 2018), identical to the class in batch_experiments/exp2_split_init.py
        (thesis Chapter 4, Experiment 2) so that all standard-EEGNet results come from one implementation.
        F1=8 temporal filters (kernel = half the sampling rate), depthwise spatial conv D=2 (max-norm 1),
        separable conv = depthwise (1,16) + 1x1 pointwise to F2=16, average pooling 4 and 8,
        dropout 0.25 (the cross-subject setting of Lawhern et al.), linear classifier with max-norm 0.25,
        PyTorch default BatchNorm. Max-norm is applied to the weights before each training forward pass."""
        def __init__(self, n_classes, chans, samples, kern=64, F1=8, D=2, F2=16, drop=0.25):
            super().__init__()
            self.temporal = nn.Sequential(nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False), nn.BatchNorm2d(F1))
            self.spatial = nn.Conv2d(F1, F1 * D, (chans, 1), groups=F1, bias=False)
            self.block1 = nn.Sequential(nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop))
            self.block2 = nn.Sequential(
                nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),   # depthwise
                nn.Conv2d(F1 * D, F2, (1, 1), bias=False),                                       # pointwise (absent in the variant)
                nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop))
            with torch.no_grad():
                d = int(np.prod(self.block2(self.block1(self.spatial(self.temporal(torch.zeros(1, 1, chans, samples))))).shape[1:]))
            self.cls = nn.Linear(d, n_classes)

        def forward(self, x):
            if self.training:                       # max-norm (spatial filters 1.0, classifier 0.25)
                with torch.no_grad():
                    self.spatial.weight.copy_(torch.renorm(self.spatial.weight, 2, 0, 1.0))
                    self.cls.weight.copy_(torch.renorm(self.cls.weight, 2, 0, 0.25))
            x = self.block2(self.block1(self.spatial(self.temporal(x))))
            return self.cls(x.reshape(x.size(0), -1))

    return torch, nn, Conformer, EEGNet, EEGNetStd


def train_eval(Xtr, ytr, Xte, c, seed, epochs, device, T, n_classes=3):
    torch, nn, Conformer, EEGNet, EEGNetStd = T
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
    if c["model"] == "eegnet":
        model = EEGNet(n_classes, chans, samples)
    elif c["model"] == "eegnet_std":
        model = EEGNetStd(n_classes, chans, samples, kern=c.get("kern") or int(round(fs_of(c) / 2)))
    else:
        model = Conformer(n_classes, chans, samples, c)
    model = model.to(device)
    constrain = getattr(model, "constrain", None)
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
            if constrain:
                constrain()
        sch.step()
    model.eval()
    preds = []
    te = tt(Xte, torch.float32).unsqueeze(1)
    with torch.no_grad():
        for i in range(0, len(te), 256):
            preds.extend(model(te[i:i + 256].to(device)).argmax(1).cpu().tolist())
    return np.array(preds, dtype=np.int64)


def load_done(path):
    """(experiment, config, seed, fold) -> set of participants recorded for that fold."""
    done = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.setdefault((r["experiment"], r["config"], int(r["seed"]), int(r["fold"])), set()).add(r["participant"])
    return done


def purge(path, keys):
    """Delete the rows of incompletely recorded folds before retraining; the original is kept as .bak."""
    import shutil
    shutil.copyfile(path, path + ".bak")
    with open(path + ".bak", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    ix = [head.index(k) for k in ("experiment", "config", "seed", "fold")]
    keep = [r for r in body if (r[ix[0]], r[ix[1]], int(r[ix[2]]), int(r[ix[3]])) not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(keep)
    print(f"[INFO] removing {len(body) - len(keep)} rows of {len(keys)} incompletely recorded folds before retraining (original kept as {path}.bak)")


def rows_for_fold(exp, name, seed, fold, pred, yte, gte, anon):
    rows = []
    for p in np.unique(gte):
        m = gte == p
        cm = np.zeros((3, 3), int)
        for t, q in zip(yte[m], pred[m]):
            cm[t, q] += 1
        n_c = cm.sum(1)
        ok_c = np.diag(cm)
        rows.append([exp, name, seed, fold, anon[p], int(m.sum()), f"{(pred[m] == yte[m]).mean():.6f}",
                     *n_c.tolist(), *ok_c.tolist(), *cm.flatten().tolist()])
    return rows


HEADER = (["experiment", "config", "seed", "fold", "participant", "n", "acc",
           "n0", "n1", "n2", "ok0", "ok1", "ok2"] + [f"cm{i}{j}" for i in range(3) for j in range(3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--X", required=True); ap.add_argument("--y", required=True); ap.add_argument("--groups", required=True)
    ap.add_argument("--experiments", nargs="+", default=["public"], choices=["public"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--only", nargs="+", default=None, help="run only these configurations (e.g. --only pub_eegnet_std)")
    ap.add_argument("--max_participants", type=int, default=None)
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--fs0", type=float, required=True, help="input sampling rate (EEGMMIDB 160, BCI IV-2a 250)")
    ap.add_argument("--prefilter", action="store_true", help="apply the epoch-wise 4-40 Hz filter and z-score first")
    args = ap.parse_args()
    if args.smoke_test:
        args.epochs, args.max_participants, args.n_folds = 2, 10, 2
        args.seeds = args.seeds or [0]

    global FS0
    FS0 = int(args.fs0)
    X = np.load(args.X, mmap_mode="r")
    y = np.load(args.y).astype(np.int64)
    g = np.load(args.groups, allow_pickle=True)
    if not (len(X) == len(y) == len(g)):
        sys.exit(f"[ERROR] lengths differ: X={len(X)}, y={len(y)}, groups={len(g)}")
    participants = np.array(sorted(set(g.tolist())))
    anon = {p: f"P{i + 1:02d}" for i, p in enumerate(participants)}
    if args.max_participants:
        participants = participants[:args.max_participants]
        keep = np.isin(g, participants)
        X, y, g = np.asarray(X[keep]), y[keep], g[keep]
    else:
        X = np.asarray(X)
    if args.prefilter:
        print("[INFO] applying the epoch-wise 4-40 Hz filter and z-score...")
        X = bandlimit(np.asarray(X, dtype=np.float32), 4, 40, fs=FS0)
    print(f"[INFO] X={X.shape}, {len(participants)} participants, class counts {np.bincount(y)}")

    done = load_done(args.out)
    plan = []
    for exp in args.experiments:
        seeds = args.seeds if args.seeds is not None else [0, 1, 2, 3, 4]
        for c in make_configs(exp, args):
            for s in seeds:
                for f in range(args.n_folds):
                    plan.append((exp, c, s, f))
    if args.only:
        plan = [p for p in plan if p[1]["name"] in args.only]
        if not plan:
            sys.exit(f"[ERROR] no configuration matches --only {args.only}")
    expected = {}
    for exp, c, s, f in plan:                  # participants that must be tested in each fold
        fo = participant_folds(participants, args.n_folds, s)
        expected[(exp, c["name"], s, f)] = {anon[p] for p in fo[f]}
    partial = {k for k in expected if k in done and done[k] != expected[k]}
    if partial and not args.dry_run:
        purge(args.out, partial)
        done = load_done(args.out)
    todo = [p for p in plan if (p[0], p[1]["name"], p[2], p[3]) not in done]
    print(f"[INFO] {len(plan)} runs planned, {len(plan) - len(todo)} done, {len(todo)} to do")

    if args.dry_run:
        seen = set()
        for exp, c, s, f in plan:
            if c["name"] in seen:
                continue
            seen.add(c["name"])
            Xp, yp, gp = prepare(X[:200], y[:200], g[:200], c)
            print(f"  {exp:10s} {c['name']:18s} input {Xp.shape[1:]}  tokens {n_tokens(Xp.shape[2], c):4d}  "
                  f"transformer={c['transformer']} pe={c['pe']} model={c['model']}")
        for s in sorted({p[2] for p in plan}):
            fo = participant_folds(participants, args.n_folds, s)
            print(f"  seed {s}: test participants per fold {[len(x) for x in fo]}")
        return

    if not todo:
        print("[DONE] nothing to do.")
        return
    T = build_torch()
    torch = T[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device: {device}")
    new_file = not os.path.exists(args.out)
    cache_key, cache = None, None
    t0, n_done = time.time(), 0
    with open(args.out, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(HEADER); fh.flush()
        for exp, c, s, f in todo:
            key = c["name"]
            if cache_key != key:
                cache = prepare(X, y, g, c)
                cache_key = key
            Xp, yp, gp = cache
            folds = participant_folds(participants, args.n_folds, s)
            te_mask = np.isin(gp, list(folds[f]))
            pred = train_eval(Xp[~te_mask], yp[~te_mask], Xp[te_mask], c, s * 1000 + f, args.epochs, device, T)
            rows = rows_for_fold(exp, key, s, f, pred, yp[te_mask], gp[te_mask], anon)
            w.writerows(rows); fh.flush()
            n_done += 1
            el = time.time() - t0
            print(f"[{n_done}/{len(todo)}] {exp}/{key} seed {s} fold {f}: accuracy {np.mean(pred == yp[te_mask]):.4f} "
                  f"(elapsed {el / 60:.1f} min, about {el / n_done * (len(todo) - n_done) / 60:.1f} min left)", flush=True)


if __name__ == "__main__":
    main()
