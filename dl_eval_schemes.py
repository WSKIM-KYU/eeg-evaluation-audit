# -*- coding: utf-8 -*-
"""
딥러닝 모델(EEG-Conformer, CNN-only, EEGNet)을 JNE 원고와 같은 PhysioNet 설계와 평가 방식으로 평가한다.

대상 (JNE 원고 2.1-2.4와 같은 설정)
  - EEGMMIDB 109명, 18채널(10-20), 160 Hz
  - 블록 설계: R01(눈 뜸) vs R02(눈 감음), 기록 1개 = 클래스 1개
  - 교차 설계: R04, R08, R12의 상상 왼주먹(T1) vs 오른주먹(T2), 시행 안의 창만 사용
  - 전처리: 런마다 평균 제거 -> 60 Hz 노치(Q=30) -> 1-45 Hz 4차 영위상 Butterworth -> 앞뒤 1.5 s 버림
  - 2 s 창, 1 s 간격(50% 겹침). 딥러닝 입력은 창마다 채널별 z-score

평가 방식
  random : 모든 창을 섞어 5겹 층화 분할 (같은 기록/시행의 창이 학습과 시험에 함께 들어감)
  time   : 런마다 앞 60% 안의 창으로 학습, 60% 지점에서 2 s 이후 시작하는 창으로 시험 (1회)
  cross  : 참가자를 10겹으로 나누어 한 참가자의 창을 모두 함께 시험 (참가자 간)
  trial  : 교차 설계만. 시행 단위로 5겹 분할 (한 시행의 창은 함께 시험).
           JNE의 랜덤 포레스트는 참가자마다 따로 학습했지만, 딥러닝은 참가자 한 명의 자료로
           학습하기에 너무 작으므로 모든 참가자의 시행을 함께 나눈다(참가자는 학습과 시험에 공유됨).
           원고 방법에 이 차이를 밝힌다.
  참가자별 정확도는 각 참가자의 시험 예측(겹 밖 예측)으로 계산한다.

학습 설정과 모델 구조는 eeg_networks.py와 같다(Adam 1e-3, wd 1e-3, StepLR(30, 0.5),
100 에포크, 배치 64, 검증·조기종료 없음). eeg_networks.py가 같은 폴더에 있어야 한다.

사용법 (eeg_networks.py가 있는 폴더에서)
  1) 시험 실행(몇 분):  python dl_eval_schemes.py --quick
  2) 본 실행:          python dl_eval_schemes.py --seeds 0 1 2
  3) 요약:             python dl_eval_schemes.py --summarize
  중간에 멈추면 같은 명령을 다시 실행하면 끝난 겹은 건너뛴다.

데이터: MNE가 EEGMMIDB를 내려받는다(처음 한 번, 약 3.4 GB 중 필요한 런만).
  이미 받은 폴더가 있으면 --mne_path 로 지정. 창 자료는 --cache(npz)에 저장해 다시 쓴다.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from sklearn.model_selection import KFold, StratifiedKFold

FS = 160
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "C4", "T8",
            "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
WIN, STEP, EDGE = 2.0, 1.0, 1.5
MODELS = {
    "conformer": dict(model="conformer", transformer=True, pe=False, kernel_mode="samples"),
    "cnn_only": dict(model="conformer", transformer=False, pe=False, kernel_mode="samples"),
    "eegnet": dict(model="eegnet", transformer=False, pe=False, kernel_mode="samples"),
    # 표준 EEGNet-8,2 (Lawhern et al. 2018): 점별 합성곱 포함, 시간 커널 = 표본화율의 절반(160 Hz -> 80)
    "eegnet_std": dict(model="eegnet_std", transformer=False, pe=False, kernel_mode="samples", kern=80),
}
SCHEMES = {"block": ["random", "time", "cross"], "interleaved": ["random", "time", "cross", "trial"]}
HEADER = ["design", "scheme", "model", "seed", "fold", "participant", "n", "correct"]


# ------------------------------- 데이터 -------------------------------
def preprocess(data):
    """data: (채널, 샘플). 평균 제거, 60 Hz 노치, 1-45 Hz 대역통과."""
    x = data - data.mean(axis=1, keepdims=True)
    b, a = iirnotch(60.0, 30.0, fs=FS)
    x = filtfilt(b, a, x, axis=1)
    sos = butter(4, [1.0, 45.0], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=1)


def windows_in(lo, hi):
    """[lo, hi) 초 구간에 완전히 들어가는 2 s 창의 시작 시각(1 s 간격)."""
    starts, t = [], lo
    while t + WIN <= hi + 1e-9:
        starts.append(t)
        t += STEP
    return starts


def cut(x, start_s):
    i = min(int(round(start_s * FS)), x.shape[1] - int(WIN * FS))
    w = x[:, i:i + int(WIN * FS)]
    m, s = w.mean(axis=1, keepdims=True), w.std(axis=1, keepdims=True) + 1e-8
    return ((w - m) / s).astype(np.float32)


def load_run(subject, run, mne_path):
    import mne
    from mne.datasets import eegbci
    path = eegbci.load_data(subject, [run], path=mne_path, update_path=False, verbose="ERROR")[0]
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    eegbci.standardize(raw)
    if abs(raw.info["sfreq"] - FS) > 1e-6:   # 일부 참가자(예: S088, S092, S100)는 128 Hz
        print(f"  [주의] S{subject:03d} R{run:02d}: {raw.info['sfreq']:.0f} Hz -> {FS} Hz로 재표본화")
        raw.resample(FS, verbose="ERROR")
    data = raw.get_data(picks=CHANNELS)
    ann = [(float(o), float(d), str(s)) for o, d, s in zip(raw.annotations.onset, raw.annotations.duration,
                                                          raw.annotations.description)]
    return data, ann


def build_dataset(subjects, mne_path, loader=load_run):
    X, y, subj, unit, run_ids, tstart, kept_len = [], [], [], [], [], [], []
    unit_id = 0
    for s in subjects:
        for run, design in [(1, "block"), (2, "block"), (4, "interleaved"), (8, "interleaved"), (12, "interleaved")]:
            data, ann = loader(s, run, mne_path)
            x = preprocess(data)
            dur = x.shape[1] / FS
            lo, hi = EDGE, dur - EDGE
            if design == "block":
                segs = [(lo, hi, 0 if run == 1 else 1)]
            else:
                # 랜덤 포레스트(public_replication.py)와 같게: 시행 구간 [onset, onset+dur) 안의 창, run 끝 1.5 s 제거 없음
                segs = [(max(o, 0.0), min(o + d, dur), 0 if desc == "T1" else 1)
                        for o, d, desc in ann if desc in ("T1", "T2") and d > 0]
            for a, b, lab in segs:
                st = windows_in(a, b)
                if not st:
                    continue
                for t in st:
                    X.append(cut(x, t))
                    y.append(lab)
                    subj.append(s)
                    unit.append(unit_id)
                    run_ids.append(run)
                    tstart.append(t)          # run 안의 절대 시각 (public_replication.py의 onset)
                    kept_len.append(dur)      # run 전체 길이 (public_replication.py의 dur)
                unit_id += 1
        print(f"  S{s:03d} 완료, 누적 창 {len(X):,}", flush=True)
    return dict(X=np.stack(X), y=np.array(y, np.int64), subj=np.array(subj), unit=np.array(unit),
                run=np.array(run_ids), t=np.array(tstart), L=np.array(kept_len))


def design_mask(D, design):
    return np.isin(D["run"], [1, 2]) if design == "block" else np.isin(D["run"], [4, 8, 12])


# ------------------------------- 분할 -------------------------------
def folds(D, idx, scheme, seed):
    """idx: 해당 설계의 창 번호. (학습 번호, 시험 번호) 목록을 돌려준다."""
    y, subj, unit, t, L = D["y"][idx], D["subj"][idx], D["unit"][idx], D["t"][idx], D["L"][idx]
    if scheme == "random":
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        return [(idx[tr], idx[te]) for tr, te in skf.split(np.zeros(len(idx)), y)]
    if scheme == "time":
        cut60 = 0.6 * L
        tr = (t + WIN) <= cut60 + 1e-9
        te = t >= cut60 + 2.0 - 1e-9
        return [(idx[tr], idx[te])]
    if scheme == "cross":
        ps = np.unique(subj)
        out = []
        for _, te_p in KFold(min(10, len(ps)), shuffle=True, random_state=seed).split(ps):
            te = np.isin(subj, ps[te_p])
            out.append((idx[~te], idx[te]))
        return out
    if scheme == "trial":
        units = np.unique(unit)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(units)
        out = []
        for k in range(5):
            te = np.isin(unit, perm[k::5])
            out.append((idx[~te], idx[te]))
        return out
    raise ValueError(scheme)


# ------------------------------- 실행 -------------------------------
def done_keys(path):
    """(design, scheme, model, seed, fold) -> 그 겹에 기록된 참가자 집합."""
    keys = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                keys.setdefault((r["design"], r["scheme"], r["model"], r["seed"], r["fold"]), set()).add(r["participant"])
    return keys


def purge(path, keys):
    """덜 기록된 겹의 행을 지운다(다시 학습하기 전). 원본은 .bak으로 남긴다."""
    import shutil
    shutil.copyfile(path, path + ".bak")
    with open(path + ".bak", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    keep = [r for r in body if tuple(r[:5]) not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(keep)
    print(f"[INFO] 덜 기록된 겹 {len(keys)}개의 행 {len(body) - len(keep)}개를 지우고 다시 학습합니다 (원본 {path}.bak)")


def train_fn_torch(device_arg):
    sys.path.insert(0, os.getcwd())
    import eeg_networks as ar
    T = ar.build_torch()
    torch = T[0]
    device = device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 장치: {device}")

    def fn(Xtr, ytr, Xte, model, seed, epochs):
        return ar.train_eval(Xtr, ytr, Xte, MODELS[model], seed, epochs, device, T, n_classes=2)
    return fn


def run(args, train_fn=None):
    if os.path.exists(args.cache):
        D = dict(np.load(args.cache))
        print(f"[INFO] 창 자료 불러옴: {args.cache} ({len(D['y']):,}개)")
    else:
        subjects = list(range(1, 110))
        if args.quick:
            subjects = subjects[:6]
        print(f"[INFO] EEGMMIDB {len(subjects)}명 전처리 시작")
        D = build_dataset(subjects, args.mne_path)
        np.savez(args.cache, **D)
    # 랜덤 포레스트 분석(JNE 표 3)과 같은 창을 쓰는지 확인: 109명 기준 블록 12,421창/218기록, 교차 14,902창/4,918시행
    for design in ("block", "interleaved"):
        m = design_mask(D, design)
        print(f"[확인] {design:11s} 창 {int(m.sum()):,}  단위(기록/시행) {len(np.unique(D['unit'][m])):,}  "
              f"참가자 {len(np.unique(D['subj'][m]))}", flush=True)
    anon = {s: f"S{s:03d}" for s in np.unique(D["subj"])}   # 공개 데이터의 원래 번호
    train_fn = train_fn or train_fn_torch(args.device)
    done = done_keys(args.out)
    # 완결성 검사: 겹에 기록된 참가자가 그 겹의 시험 참가자와 다르면(중간에 끊긴 기록) 지우고 다시 학습
    partial = set()
    for design in args.designs:
        idx = np.flatnonzero(design_mask(D, design))
        for scheme in SCHEMES[design]:
            if scheme not in args.schemes:
                continue
            for seed in args.seeds:
                for k, (_, te) in enumerate(folds(D, idx, scheme, seed)):
                    exp = {anon[s] for s in np.unique(D["subj"][te])}
                    for model in args.models:
                        key = (design, scheme, model, str(seed), str(k))
                        if key in done and done[key] != exp:
                            partial.add(key)
    if partial:
        purge(args.out, partial)
        done = done_keys(args.out)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for design in args.designs:
            idx = np.flatnonzero(design_mask(D, design))
            for scheme in SCHEMES[design]:
                if scheme not in args.schemes:
                    continue
                for seed in args.seeds:
                    fl = folds(D, idx, scheme, seed)
                    for model in args.models:
                        for k, (tr, te) in enumerate(fl):
                            key = (design, scheme, model, str(seed), str(k))
                            if key in done:
                                continue
                            t0 = time.time()
                            pred = train_fn(D["X"][tr], D["y"][tr], D["X"][te], model, seed * 1000 + k, args.epochs)
                            ok = pred == D["y"][te]
                            for s in np.unique(D["subj"][te]):
                                m = D["subj"][te] == s
                                w.writerow([design, scheme, model, seed, k, anon[s], int(m.sum()), int(ok[m].sum())])
                            f.flush()
                            print(f"{design:11s} {scheme:6s} {model:9s} seed {seed} fold {k}: "
                                  f"학습 {len(tr):,} 시험 {len(te):,} 정확도 {ok.mean():.3f} ({(time.time() - t0) / 60:.1f}분)",
                                  flush=True)


# ------------------------------- 요약 -------------------------------
def summarize(path, n_boot=5000):
    import collections
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for r in rows:   # (design, scheme, model, seed) -> participant -> [n, correct]
        a = acc[(r["design"], r["scheme"], r["model"], r["seed"])][r["participant"]]
        a[0] += int(r["n"]); a[1] += int(r["correct"])
    per = collections.defaultdict(dict)   # (design, scheme, model) -> participant -> mean over seeds
    seeds = collections.defaultdict(set)
    for (d, sc, m, sd), P in acc.items():
        seeds[(d, sc, m)].add(sd)
        for p, (n, c) in P.items():
            per[(d, sc, m)].setdefault(p, []).append(c / n)
    rng = np.random.default_rng(0)
    out = ["딥러닝 평가 방식 비교 (참가자별 정확도의 평균 [참가자 부트스트랩 95% CI], 시드 평균)", ""]

    def ci(v):
        b = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
        return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    for d in ("block", "interleaved"):
        for m in MODELS:
            line = []
            for sc in SCHEMES[d]:
                P = per.get((d, sc, m))
                if not P:
                    continue
                v = np.array([np.mean(x) for x in P.values()])
                mu, lo, hi = ci(v)
                line.append(f"{sc} {mu:.3f} [{lo:.3f}, {hi:.3f}] (n={len(v)}, 시드 {len(seeds[(d, sc, m)])})")
            if line:
                out.append(f"{d:11s} {m:9s} " + " | ".join(line))
            for a_, b_ in [("random", "cross"), ("random", "trial"), ("random", "time")]:
                A, B = per.get((d, a_, m)), per.get((d, b_, m))
                if not A or not B:
                    continue
                ps = sorted(set(A) & set(B))
                diff = np.array([np.mean(A[p]) - np.mean(B[p]) for p in ps])
                mu, lo, hi = ci(diff)
                out.append(f"    {a_} - {b_}: {mu:+.3f} [{lo:+.3f}, {hi:+.3f}], 양수 {int((diff > 0).sum())}/{len(ps)}")
        out.append("")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.splitext(path)[0] + "_summary.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mne_path", default=None, help="EEGMMIDB를 받을/받은 폴더 (기본: MNE 기본 폴더)")
    ap.add_argument("--cache", default="eegmmidb_windows_v2.npz")
    ap.add_argument("--out", default="dl_schemes_results_v2.csv")
    ap.add_argument("--designs", nargs="+", default=["block", "interleaved"])
    ap.add_argument("--schemes", nargs="+", default=["random", "time", "cross", "trial"])
    ap.add_argument("--models", nargs="+", default=["conformer", "cnn_only", "eegnet"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true", help="6명, 2 에포크, 시드 0으로 동작만 확인")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.out)
        return
    if a.quick:
        a.epochs, a.seeds = 2, [0]
        a.cache = "eegmmidb_windows_quick_v2.npz"
        a.out = "dl_schemes_quick.csv"
    run(a)
    print(f"[완료] {a.out}. 요약: python dl_eval_schemes.py --summarize" + (" --out " + a.out if a.quick else ""))


if __name__ == "__main__":
    main()
