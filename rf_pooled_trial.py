# -*- coding: utf-8 -*-
"""
랜덤 포레스트(RF)에 딥러닝과 같은 '통합 시행 분할'을 적용한다 (GPU 불필요).

목적: 표 5에서 RF의 시행 단위 분할은 참가자마다 따로 학습한 것이고, 딥러닝은 모든 참가자의
시행을 함께 5겹으로 나눈 것이라 조건이 다르다. 이 스크립트는 RF에도 딥러닝과 똑같은 규칙
(dl_eval_schemes.py의 folds(), 같은 시드)의 분할을 적용해 조건을 맞춘다.

대상: EEGMMIDB 109명, 교차 설계(R04, R08, R12; 상상 왼주먹 T1 대 오른주먹 T2)와 블록 설계(R01, R02)
특징: dl_eval_schemes.py와 같은 전처리와 창(2 s, 1 s 간격) -> z-score 없이
      Welch(1 s Hann, 50% 겹침) 로그 대역 파워 5대역 x 18채널 = 90개
분류기: RandomForest(300 trees, min_samples_leaf=2)

평가 (교차 설계)
  random       : 창 5겹 층화 무작위 분할        (표 1의 0.621과 비교해 재현 확인)
  cross        : 참가자 10겹                    (표 1의 0.548과 비교)
  trial_within : 참가자마다 시행 5겹, 따로 학습 (표 1의 0.482와 비교)
  trial_pooled : 모든 참가자의 시행을 함께 5겹  (새 결과. 딥러닝의 시행 단위 분할과 같은 조건)
블록 설계는 random, cross만 실행한다(재현 확인용).

사용법 (dl_eval_schemes.py와 같은 폴더에서)
  python rf_pooled_trial.py --quick            (6명, 동작 확인)
  python rf_pooled_trial.py                    (본 실행, 시드 0 1 2)
  이미 받은 EEGMMIDB 폴더가 있으면 --mne_path 지정
출력: rf_pooled_results.csv, rf_pooled_summary.txt  -> 두 파일을 대화창에 올려 주세요.
주의: random/cross/trial_within 값이 표 1과 0.01 이상 다르면 특징 정의가 원 코드와 다른 것이니 알려 주세요.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.getcwd())
import dl_eval_schemes as de

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]


def feat_cut(x, start_s):
    i = int(round(start_s * de.FS))
    w = x[:, i:i + int(de.WIN * de.FS)]
    f, p = welch(w, fs=de.FS, window="hann", nperseg=de.FS, noverlap=de.FS // 2, axis=1)
    out = [np.log(p[:, (f >= lo) & (f < hi)].mean(axis=1) + 1e-20) for lo, hi in BANDS]
    return np.concatenate(out).astype(np.float32)   # 5대역 x 18채널


def rf(seed, trees):
    return RandomForestClassifier(n_estimators=trees, min_samples_leaf=2, random_state=seed, n_jobs=-1)


def within_trial_folds(D, idx, seed):
    """참가자마다 시행을 5겹으로 나누고 그 참가자의 창만으로 학습/시험."""
    out = []
    for s in np.unique(D["subj"][idx]):
        ii = idx[D["subj"][idx] == s]
        units = np.unique(D["unit"][ii])
        perm = np.random.default_rng(seed + int(s)).permutation(units)
        for k in range(5):
            te = np.isin(D["unit"][ii], perm[k::5])
            if te.any() and (~te).any():
                out.append((ii[~te], ii[te]))
    return out


def run(a, loader=None):
    cache = "rf_features_quick.npz" if a.quick else a.cache
    if os.path.exists(cache):
        D = dict(np.load(cache))
    else:
        subjects = list(range(1, 110))[:6] if a.quick else list(range(1, 110))
        de.cut = feat_cut                        # z-score 창 대신 대역 파워 특징을 만든다
        D = de.build_dataset(subjects, a.mne_path, loader or de.load_run)
        np.savez(cache, **D)
    print(f"[INFO] 창 {len(D['y']):,}개, 특징 {D['X'].shape[1]}개, 참가자 {len(np.unique(D['subj']))}명")
    rows = []
    plan = [("block", ["random", "cross"]), ("interleaved", ["random", "cross", "trial_within", "trial_pooled"])]
    for design, schemes in plan:
        idx = np.where(de.design_mask(D, design))[0]
        for scheme in schemes:
            for seed in a.seeds:
                if scheme == "trial_within":
                    fl = within_trial_folds(D, idx, seed)
                else:
                    fl = de.folds(D, idx, "trial" if scheme == "trial_pooled" else scheme, seed)
                seen = np.zeros(len(D["y"]), int)
                pred = np.full(len(D["y"]), -1)
                for tr, te in fl:
                    if scheme == "trial_pooled":      # 한 시행의 창이 학습과 시험에 함께 들어가지 않는지 확인
                        assert not set(D["unit"][tr]) & set(D["unit"][te])
                    if scheme == "cross":
                        assert not set(D["subj"][tr]) & set(D["subj"][te])
                    m = rf(seed, a.trees).fit(D["X"][tr], D["y"][tr])
                    pred[te] = m.predict(D["X"][te]); seen[te] += 1
                assert (seen[idx] == 1).all(), f"{design}/{scheme}: 시험에 한 번씩 들어가지 않은 창이 있음"
                for s in np.unique(D["subj"][idx]):
                    ii = idx[D["subj"][idx] == s]
                    rows.append([design, scheme, seed, f"S{int(s):03d}", len(ii), int((pred[ii] == D["y"][ii]).sum())])
                acc = np.mean([r[5] / r[4] for r in rows if r[:3] == [design, scheme, seed]])
                print(f"  {design:11s} {scheme:13s} seed {seed}: {acc:.3f}", flush=True)
    out = "rf_pooled_quick.csv" if a.quick else a.out
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["design", "scheme", "seed", "participant", "n", "correct"]); w.writerows(rows)
    summarize(out, a.seeds)


def summarize(path, seeds, n_boot=5000):
    R = list(csv.DictReader(open(path, encoding="utf-8")))
    rng = np.random.default_rng(0)
    parts = sorted({r["participant"] for r in R})

    def pp(design, scheme):
        v = []
        for p in parts:
            x = [int(r["correct"]) / int(r["n"]) for r in R if r["design"] == design and r["scheme"] == scheme and r["participant"] == p]
            v.append(np.mean(x) if x else np.nan)
        return np.array(v)

    def ci(v):
        b = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
        return f"{v.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"

    L = [f"RF 통합 시행 분할 (참가자 {len(parts)}명, 시드 {list(seeds)} 평균, 참가자 부트스트랩 95% CI)", ""]
    for design, schemes in [("block", ["random", "cross"]), ("interleaved", ["random", "cross", "trial_within", "trial_pooled"])]:
        A = {s: pp(design, s) for s in schemes}
        for s in schemes:
            L.append(f"{design:11s} {s:13s} {ci(A[s])}")
        pairs = [("random", "cross")] + ([("random", "trial_within"), ("random", "trial_pooled"), ("trial_pooled", "cross")] if design == "interleaved" else [])
        for x, y in pairs:
            d = A[x] - A[y]
            L.append(f"    {x} - {y}: {ci(d)}, 양수 {int((d > 0).sum())}/{len(d)}")
        L.append("")
    L.append("표 1(시드 0, 참고): 블록 random 0.902, cross 0.764 / 교차 random 0.621, cross 0.548, trial_within 0.482")
    txt = "\n".join(L)
    print(txt)
    with open(os.path.splitext(path)[0].replace("_results", "") + "_summary.txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mne_path", default=None)
    ap.add_argument("--cache", default="rf_features.npz")
    ap.add_argument("--out", default="rf_pooled_results.csv")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args())
