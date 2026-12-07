# -*- coding: utf-8 -*-
"""
교차 설계에서 런(기록) 전체를 시험으로 빼는 평가 (JNE-112069 심사의견 2 대응, GPU 불필요)

심사의견 2: 무작위 분할과 참가자 간 평가의 차이를 전부 누수로 볼 수 없다. 앞의 것은 학습에 쓰인 기록의
윈도우를, 뒤의 것은 처음 보는 참가자를 예측한다. 같은 참가자의 독립된 기록 전체를 시험으로 빼는 분석이
두 효과를 나누는 데 도움이 된다.

EEGMMIDB 교차 설계는 같은 과제(상상 왼주먹 T1 / 오른주먹 T2)를 런 3개(R04, R08, R12)로 기록했으므로
이 분석이 가능하다. 블록 설계(R01, R02)는 클래스마다 기록이 하나뿐이라 불가능하다.

평가 (교차 설계, rf_pooled_trial.py와 같은 특징·분류기·시드)
  run_pooled : 런 3겹. 겹 k에서 모든 참가자의 k번째 런을 시험, 나머지 두 런(모든 참가자)으로 학습.
               시험 참가자의 다른 런은 학습에 들어간다 = '본 참가자의 처음 보는 기록'.
  run_within : 참가자마다 따로 학습. 두 런으로 학습, 남은 런으로 시험 (trial_within과 짝).
비교 대상은 rf_pooled_results.csv(이미 실행한 random, cross, trial_within, trial_pooled)에서 읽는다.

보고 항목 (결과를 보기 전에 정함; 판정 임계값은 두지 않는다)
  각 방식의 참가자별 정확도 평균 [참가자 부트스트랩 95% CI]
  random - run_pooled      : 같은 기록·시행의 윈도우를 공유하는 효과와 기록 간 차이의 합
  trial_pooled - run_pooled: 같은 기록의 다른 시행을 공유하는 효과(시행 단위 분할도 기록은 공유한다)
  run_pooled - cross       : 본 참가자의 새 기록과 처음 보는 참가자의 차이
  trial_within - run_within: 참가자별 모델에서 같은 비교
  런별 정확도(R04, R08, R12 시험)
해석 제한: 런은 기록 순서와 함께 바뀌므로 런 간 차이에는 시간 경과(피로, 전극 상태 변화)가 섞인다.
           run_pooled와 cross는 학습 자료의 양도 다르다.

사용법 (rf_pooled_trial.py를 실행했던 폴더에서; rf_features.npz와 rf_pooled_results.csv를 그대로 씀)
  python rf_run_heldout.py --quick     (참가자 6명, 동작 확인)
  python rf_run_heldout.py             (본 실행, 시드 0 1 2)
  --jobs N  RF 코어 수 (기본 6; 실험 3이 돌고 있으면 그대로 두세요)
출력: rf_run_heldout_results.csv, rf_run_heldout_summary.txt -> 요약 파일을 대화창에 올려 주세요.
"""
import argparse
import csv
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier

RUNS = [4, 8, 12]


def rf(seed, trees, jobs):
    return RandomForestClassifier(n_estimators=trees, min_samples_leaf=2, random_state=seed, n_jobs=jobs)


def fit_predict(X, y, tr, te, seed, trees, jobs):
    m = rf(seed, trees, jobs).fit(X[tr], y[tr])
    m.set_params(n_jobs=1)                      # 병렬 예측의 동률 처리 차이를 없앤다
    return m.predict(X[te])


def run(a):
    D = dict(np.load(a.cache))
    idx = np.where(np.isin(D["run"], RUNS))[0]
    if a.quick:
        keep = np.unique(D["subj"][idx])[:6]
        idx = idx[np.isin(D["subj"][idx], keep)]
    X, y, subj, runid = D["X"], D["y"], D["subj"], D["run"]
    parts = np.unique(subj[idx])
    print(f"[INFO] 교차 설계 창 {len(idx):,}개, 참가자 {len(parts)}명, 런 {RUNS}")
    rows = []
    for seed in a.seeds:
        # run_pooled
        pred = np.full(len(y), -1); seen = np.zeros(len(y), int)
        for r in RUNS:
            te = idx[runid[idx] == r]; tr = idx[runid[idx] != r]
            assert not set(zip(subj[te], runid[te])) & set(zip(subj[tr], runid[tr]))
            pred[te] = fit_predict(X, y, tr, te, seed, a.trees, a.jobs); seen[te] += 1
        assert (seen[idx] == 1).all()
        for s in parts:
            for r in RUNS:
                ii = idx[(subj[idx] == s) & (runid[idx] == r)]
                if len(ii):
                    rows.append(["run_pooled", seed, f"S{int(s):03d}", r, len(ii), int((pred[ii] == y[ii]).sum())])
        # run_within
        for s in parts:
            ps = idx[subj[idx] == s]
            for r in RUNS:
                te = ps[runid[ps] == r]; tr = ps[runid[ps] != r]
                if len(te) == 0 or len(np.unique(y[tr])) < 2:
                    continue
                p = fit_predict(X, y, tr, te, seed, a.trees, 1)
                rows.append(["run_within", seed, f"S{int(s):03d}", r, len(te), int((p == y[te]).sum())])
        for sc in ["run_pooled", "run_within"]:
            acc = participant_means([r for r in rows if r[0] == sc and r[1] == seed])
            print(f"  {sc:11s} seed {seed}: {np.nanmean(list(acc.values())):.3f}", flush=True)
    out = "rf_run_heldout_quick.csv" if a.quick else a.out
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["scheme", "seed", "participant", "test_run", "n", "correct"]); w.writerows(rows)
    summarize(out, a)


def participant_means(rows):
    """한 참가자의 정확도 = 시험 창 전체의 정답 비율(런을 합침)."""
    acc = {}
    for p in sorted({r[2] for r in rows}):
        n = sum(r[4] for r in rows if r[2] == p); c = sum(r[5] for r in rows if r[2] == p)
        acc[p] = c / n
    return acc


def summarize(path, a, n_boot=5000):
    rng = np.random.default_rng(0)
    R = [[r["scheme"], int(r["seed"]), r["participant"], int(r["test_run"]), int(r["n"]), int(r["correct"])]
         for r in csv.DictReader(open(path, encoding="utf-8"))]
    A = {}
    for sc in ["run_pooled", "run_within"]:
        per_seed = [participant_means([r for r in R if r[0] == sc and r[1] == s]) for s in a.seeds]
        A[sc] = {p: np.mean([d[p] for d in per_seed if p in d]) for p in per_seed[0]}
    if os.path.exists(a.pooled):
        P = list(csv.DictReader(open(a.pooled, encoding="utf-8")))
        for sc in ["random", "cross", "trial_within", "trial_pooled"]:
            d = {}
            for p in A["run_pooled"]:
                x = [int(r["correct"]) / int(r["n"]) for r in P if r["design"] == "interleaved" and r["scheme"] == sc
                     and r["participant"] == p and int(r["seed"]) in a.seeds]
                if x: d[p] = np.mean(x)
            if d: A[sc] = d
    parts = sorted(set.intersection(*[set(v) for v in A.values()]))

    def ci(v):
        b = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
        return f"{v.mean():.4f} [{np.percentile(b, 2.5):.4f}, {np.percentile(b, 97.5):.4f}]"

    V = {k: np.array([A[k][p] for p in parts]) for k in A}
    L = [f"교차 설계, 런 전체를 시험으로 뺀 평가 (참가자 {len(parts)}명, 시드 {list(a.seeds)} 평균, 참가자 부트스트랩 95% CI)", ""]
    for k in ["random", "trial_pooled", "run_pooled", "cross", "trial_within", "run_within"]:
        if k in V: L.append(f"  {k:13s} {ci(V[k])}")
    L.append("")
    for x, z in [("random", "run_pooled"), ("trial_pooled", "run_pooled"), ("run_pooled", "cross"),
                 ("random", "cross"), ("trial_within", "run_within")]:
        if x in V and z in V:
            d = V[x] - V[z]
            L.append(f"  {x} - {z}: {ci(d)}, 양수 {int((d > 0).sum())}/{len(d)}")
    L.append("")
    for sc in ["run_pooled", "run_within"]:
        s = []
        for r_ in RUNS:
            rr = [r for r in R if r[0] == sc and r[3] == r_]
            s.append(f"R{r_:02d} {sum(r[5] for r in rr) / max(1, sum(r[4] for r in rr)):.4f}")
        L.append(f"  {sc} 시험 런별 정확도(창 합산): " + ", ".join(s))
    if "random" not in V:
        L.append(f"\n주의: {a.pooled}를 찾지 못해 random/cross/trial 비교를 하지 못했습니다.")
    L.append("\n해석 제한: 런은 기록 순서와 함께 바뀌므로 런 간 차이에는 시간 경과가 섞인다. run_pooled와 cross는 학습 자료의 양도 다르다.")
    txt = "\n".join(L); print(txt)
    with open(path.replace("_results.csv", "_summary.txt").replace(".csv", "_summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="rf_features.npz")
    ap.add_argument("--pooled", default="rf_pooled_results.csv")
    ap.add_argument("--out", default="rf_run_heldout_results.csv")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds = [0]; a.trees = 50
    run(a)
