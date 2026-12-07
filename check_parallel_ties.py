# -*- coding: utf-8 -*-
"""
랜덤 포레스트의 병렬 예측이 실제 자료의 결과에 주는 영향 확인 (CPU, 수 분)

배경: 기존 분석은 예측을 여러 스레드로 계산하였다(n_jobs=-1). 두 클래스의 득표가 정확히 같은 윈도우는
     합산 순서에 따라 실행마다 다르게 분류될 수 있다. 이 스크립트는 실제 자료(rf_features.npz)에서
     같은 분석을 병렬 예측으로 5번, 단일 스레드 예측으로 1번 돌려 차이를 센다.
대상: 블록 설계와 교차 설계, 무작위 분할(층화 5겹, 시드 0), 트리 100개와 300개
출력: parallel_ties_report.txt
  - 반복 실행 사이에 예측이 달라진 윈도우 수와 참가자별 평균 정확도의 범위
  - 득표가 정확히 같은(확률 0.5) 윈도우 수

사용법: python check_parallel_ties.py
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

F = dict(np.load("rf_features.npz"))
L = ["랜덤 포레스트 병렬 예측의 영향 (무작위 분할, 층화 5겹, 시드 0)", ""]
for design, runs in (("block", [1, 2]), ("interleaved", [4, 8, 12])):
    m = np.isin(F["run"], runs); X, y, g = F["X"][m], F["y"][m], F["subj"][m]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    for trees in (100, 300):
        models = [RandomForestClassifier(trees, min_samples_leaf=2, random_state=0, n_jobs=-1).fit(X[tr], y[tr]) for tr, _ in folds]
        def predict(jobs):
            p = np.empty(len(y), int); ties = 0
            for mdl, (_, te) in zip(models, folds):
                mdl.set_params(n_jobs=jobs); pr = mdl.predict_proba(X[te])
                p[te] = mdl.classes_[pr.argmax(1)]; ties += int((np.abs(pr[:, 0] - 0.5) < 1e-12).sum())
            return p, ties
        acc = lambda p: float(np.mean([(p[g == s] == y[g == s]).mean() for s in np.unique(g)]))
        single, ties = predict(1)
        par = [predict(-1)[0] for _ in range(5)]
        diff_single = [int((p != single).sum()) for p in par]
        diff_pair = max(int((par[i] != par[j]).sum()) for i in range(5) for j in range(i))
        accs = [acc(p) for p in par]
        L.append(f"[{design}, 트리 {trees}개] 윈도우 {len(y):,}개, 득표가 같은 윈도우 {ties}개")
        L.append(f"  단일 스레드 정확도 {acc(single):.6f}; 병렬 5회 정확도 {min(accs):.6f} - {max(accs):.6f}")
        L.append(f"  단일 스레드와 예측이 다른 윈도우 수(병렬 5회): {diff_single}; 병렬 실행 사이의 최대 차이 {diff_pair}개")
        print(L[-3]); print(L[-2]); print(L[-1], flush=True)
L += ["", "해석: 차이는 득표가 같은 윈도우에서만 생길 수 있다. 정확도 차이가 보고한 자릿수(소수 셋째 자리)보다 작으면 표의 값에는 영향이 없다."]
open("parallel_ties_report.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
