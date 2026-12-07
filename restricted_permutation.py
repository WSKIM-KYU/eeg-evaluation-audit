# -*- coding: utf-8 -*-
"""
교차 설계(상상 왼주먹 T1 대 오른주먹 T2)의 의존성 보존 순열검정에 대한 민감도 분석.
GPU 불필요. rf_features.npz(rf_pooled_trial.py가 만든 특징 파일)만 있으면 된다.

배경: 본문 검정은 한 참가자의 '모든 시행' 사이에서 레이블을 교환한다. 이는 시행이 위치와 런에
걸쳐 교환가능하다고 가정한다. 이 스크립트는 (1) 실제 자료에서 시행이 어떤 순서로 배정되어
있는지 보고하고, (2) 배정 구조를 더 많이 보존하는 제한 순열에서도 결론이 유지되는지 본다.

1단계  시행 배정 구조 보고 (몇 초)
    python restricted_permutation.py --inspect
    -> trial_order_report.txt
       런별 T1/T2 수, 이웃한 시행의 클래스가 바뀌는 비율(1이면 엄격한 교대, 약 0.5면 무작위에 가까움),
       첫 시행의 클래스, 참가자들 사이에서 순서가 같은지, 시행 위치와 클래스의 관계

2단계  순열검정 (오래 걸림. 중단 후 같은 명령으로 재개)
    python restricted_permutation.py --quick      (12명, 순열 9회. 동작 확인)
    python restricted_permutation.py              (109명, 순열 199회)
    -> restricted_perm_results.csv, restricted_perm_summary.txt

순열 방식 (모두 시행 단위. 한 시행의 창들은 같은 레이블을 받는다)
  all  : 참가자 안의 모든 시행 사이에서 레이블을 섞는다 (본문 2.8절의 검정. 재현 확인용)
  run  : 참가자의 각 런 안에서만 레이블을 섞는다 (런별 클래스 수와 런 간 차이를 보존)
  runc : run과 같되, 같은 클래스가 연속되는 최대 길이가 그 런의 실제 순서보다 길지 않은 배열 가운데
         하나를 균등하게 뽑는다 (런별 클래스 수 유지)
         (연속 길이를 제한한 유사 무작위 배정에 맞춘 순열. 1단계 보고서에서 최대 연속 길이를 확인)
  flip : 런마다 확률 1/2로 그 런의 모든 레이블을 서로 바꾼다 (런 안의 순서 구조를 그대로 보존.
         엄격한 교대 배정이라면 '어느 클래스로 시작하는가'만 바꾸는 것과 같다)
평가: 무작위 분할(창 5겹 층화, 순열된 레이블로 겹을 다시 만듦)과 참가자 간 평가(참가자 10겹)
통계량: 참가자별 평균 정확도. RF 트리 100개(본문 2.8절과 같음). p = (1 + 영분포 값 >= 관측값의 수)/(B + 1)
참고(본문 표 3): all 방식에서 무작위 분할 0.607 대 영분포 0.574, 참가자 간 0.544 대 0.500, 둘 다 p = 0.005

어느 제한 순열이 '실제 배정 구조에 맞는' 것인지는 1단계 보고서를 보고 정한다.
세 방식의 결과를 모두 보고하고, 유리한 것만 고르지 않는다.
"""
import argparse, csv, os
import numpy as np
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold

RUNS = [4, 8, 12]
SCHEMES = ["all", "run", "flip", "runc"]
EVALS = ["random", "cross"]


def load(path, quick):
    D = dict(np.load(path))
    m = np.isin(D["run"], RUNS)
    D = {k: v[m] for k, v in D.items() if k in ("X", "y", "subj", "unit", "run", "t")}
    if quick:
        keep = np.isin(D["subj"], np.unique(D["subj"])[:12])
        D = {k: v[keep] for k, v in D.items()}
    return D


def trial_table(D):
    """시행(단위)마다 한 행: 참가자, 런, 시작 시각, 레이블. 런 안에서는 시간 순서."""
    u, first = np.unique(D["unit"], return_index=True)
    T = dict(unit=u, subj=D["subj"][first], run=D["run"][first], t=D["t"][first], y=D["y"][first])
    for a in u:                                   # 한 시행의 창은 레이블이 같아야 한다
        assert len(set(D["y"][D["unit"] == a])) == 1
    o = np.lexsort((T["t"], T["run"], T["subj"]))
    return {k: v[o] for k, v in T.items()}


def inspect(D, out="trial_order_report.txt"):
    T = trial_table(D)
    L = ["교차 설계 시행 배정 구조 (R04, R08, R12; 0 = T1 왼주먹, 1 = T2 오른주먹)", ""]
    subs = np.unique(T["subj"])
    L.append(f"참가자 {len(subs)}명, 시행 {len(T['unit']):,}개, 창 {len(D['y']):,}개")
    for r in RUNS:
        seqs, n0, n1, alt, first, corr, stk = [], [], [], [], [], [], []
        for s in subs:
            y = T["y"][(T["subj"] == s) & (T["run"] == r)]
            if len(y) < 2: continue
            seqs.append("".join(map(str, y))); n0.append(int((y == 0).sum())); n1.append(int((y == 1).sum()))
            alt.append(float(np.mean(y[1:] != y[:-1]))); first.append(int(y[0])); stk.append(streak(y))
            pos = np.arange(len(y))
            corr.append(0.0 if y.std() == 0 else float(np.corrcoef(pos, y)[0, 1]))
        uniq = len(set(seqs))
        L += ["", f"[런 R{r:02d}] 참가자 {len(seqs)}명",
              f"  시행 수(창이 있는 시행): T1 평균 {np.mean(n0):.2f} (범위 {min(n0)}-{max(n0)}), T2 평균 {np.mean(n1):.2f} (범위 {min(n1)}-{max(n1)})",
              f"  이웃한 시행의 클래스가 바뀌는 비율: 평균 {np.mean(alt):.3f} (범위 {min(alt):.2f}-{max(alt):.2f}); 1.000인 참가자 {int(np.sum(np.isclose(alt, 1)))}명",
              "  같은 클래스가 연속되는 최대 길이의 분포(참가자 수): " + ", ".join(f"{k}회 {stk.count(k)}명" for k in sorted(set(stk))),
              f"  첫 시행이 T1인 참가자 {first.count(0)}명, T2인 참가자 {first.count(1)}명",
              f"  서로 다른 순서의 수: {uniq} (1이면 모든 참가자가 같은 순서)",
              f"  시행 위치와 클래스의 상관(참가자별): 평균 {np.mean(corr):+.3f}, 절댓값 평균 {np.mean(np.abs(corr)):.3f}",
              "  예시 순서 5개: " + " | ".join(seqs[:5])]
    same = []
    for s in subs:
        q = ["".join(map(str, T["y"][(T["subj"] == s) & (T["run"] == r)])) for r in RUNS]
        same.append(len(set(q)) == 1)
    L += ["", f"세 런의 순서가 서로 같은 참가자: {int(np.sum(same))}/{len(subs)}명", "",
          "해석: 바뀌는 비율이 1.000이면 엄격한 교대 배정(시행 위치의 홀짝과 클래스가 연결됨. flip이 배정 구조에 맞는 순열),",
          "      약 0.5이고 런별 클래스 수가 고정이면 런 안 무작위 배정(run이 배정 구조에 맞는 순열)에 가깝다."]
    txt = "\n".join(L); print(txt)
    open(out, "w", encoding="utf-8").write(txt + "\n")


def streak(y):
    best = cur = 1
    for i in range(1, len(y)):
        cur = cur + 1 if y[i] == y[i - 1] else 1
        best = max(best, cur)
    return best if len(y) else 0


_MEMO = {}


def _count(a, b, last, run, k):
    """0이 a개, 1이 b개 남았을 때, 같은 값이 k번을 넘게 이어지지 않도록 끝까지 채우는 방법의 수."""
    if a == 0 and b == 0: return 1
    key = (a, b, last, run, k)
    if key not in _MEMO:
        n = 0
        if a > 0 and not (last == 0 and run >= k): n += _count(a - 1, b, 0, run + 1 if last == 0 else 1, k)
        if b > 0 and not (last == 1 and run >= k): n += _count(a, b - 1, 1, run + 1 if last == 1 else 1, k)
        _MEMO[key] = n
    return _MEMO[key]


def sample_constrained(a, b, k, rng):
    """0이 a개, 1이 b개이고 최대 연속 길이가 k 이하인 배열 가운데 하나를 균등하게 뽑는다 (기각 없이 정확히)."""
    out, last, run = [], -1, 0
    while a or b:
        w0 = _count(a - 1, b, 0, run + 1 if last == 0 else 1, k) if a > 0 and not (last == 0 and run >= k) else 0
        w1 = _count(a, b - 1, 1, run + 1 if last == 1 else 1, k) if b > 0 and not (last == 1 and run >= k) else 0
        assert w0 + w1 > 0
        v = 0 if rng.random() * (w0 + w1) < w0 else 1
        run = run + 1 if v == last else 1
        last = v; out.append(v)
        if v == 0: a -= 1
        else: b -= 1
    return np.array(out)


def selftest():
    """runc 표집이 허용 배열 전체에서 균등한지 작은 예의 전수 열거로 확인한다."""
    import itertools
    from scipy.stats import chisquare
    rng = np.random.default_rng(0); L = []
    for a, b, k in [(3, 3, 2), (4, 3, 2), (5, 3, 2), (4, 4, 1), (6, 4, 2)]:
        valid = sorted({p for p in itertools.permutations([0] * a + [1] * b) if streak(np.array(p)) <= k})
        assert len(valid) == _count(a, b, -1, 0, k)
        n = 2000 * len(valid); c = {v: 0 for v in valid}
        for _ in range(n): c[tuple(sample_constrained(a, b, k, rng))] += 1
        chi, p = chisquare(list(c.values()))
        L.append(f"0이 {a}개, 1이 {b}개, 최대 연속 {k}: 허용 배열 {len(valid)}가지 (계수 일치), 표본 {n}개, 빈도 {min(c.values())}-{max(c.values())}, 균등성 카이제곱 p = {p:.3f}")
    txt = "\n".join(["runc 표집의 균등성 확인 (전수 열거)"] + L); print(txt)
    open("runc_selftest.txt", "w", encoding="utf-8").write(txt + "\n")


def permute(T, scheme, rng):
    y = T["y"].copy()
    for s in np.unique(T["subj"]):
        ms = T["subj"] == s
        if scheme == "all":
            y[ms] = rng.permutation(y[ms])
        else:
            for r in RUNS:
                m = ms & (T["run"] == r)
                if not m.any(): continue
                if scheme == "run": y[m] = rng.permutation(y[m])
                elif scheme == "runc":
                    y[m] = sample_constrained(int((y[m] == 0).sum()), int((y[m] == 1).sum()), streak(y[m]), rng)
                elif rng.random() < 0.5: y[m] = 1 - y[m]
    return y


def score(D, yw, ev, trees):
    n = len(yw); pred = np.empty(n, int)
    if ev == "random":
        folds = StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), yw)
    else:
        ps = np.unique(D["subj"])
        folds = [(np.where(~np.isin(D["subj"], ps[te]))[0], np.where(np.isin(D["subj"], ps[te]))[0])
                 for _, te in KFold(min(10, len(ps)), shuffle=True, random_state=0).split(ps)]
    for tr, te in folds:
        m = RandomForestClassifier(n_estimators=trees, min_samples_leaf=2, random_state=0, n_jobs=-1).fit(D["X"][tr], yw[tr])
        m.set_params(n_jobs=1)      # 예측은 한 스레드로: 병렬 합산 순서에 따라 득표가 같은 창의 예측이 실행마다 달라지는 것을 막는다
        pred[te] = m.predict(D["X"][te])
    return float(np.mean([np.mean(pred[D["subj"] == s] == yw[D["subj"] == s]) for s in np.unique(D["subj"])]))


def run(a):
    D = load(a.features, a.quick)
    T = trial_table(D)
    row_of = {int(u): i for i, u in enumerate(T["unit"])}       # 시행 ID -> 시행표의 행 번호 (정렬 순서에 의존하지 않음)
    assert len(row_of) == len(T["unit"]), "시행 ID가 중복됨"
    pos = np.array([row_of[int(u)] for u in D["unit"]])          # 창 -> 시행 행 번호
    assert (T["unit"][pos] == D["unit"]).all() and (T["y"][pos] == D["y"]).all() and (T["subj"][pos] == D["subj"]).all()
    out = "restricted_perm_quick.csv" if a.quick else a.out
    B = 9 if a.quick else a.B
    # 이어서 계산할 때 자료와 설정이 이전 실행과 같은지 확인한다
    import hashlib, json
    h = hashlib.sha1()
    for k in ("subj", "unit", "run", "y"): h.update(np.ascontiguousarray(D[k]).astype(np.int64).tobytes())
    h.update(np.ascontiguousarray(D["X"]).astype(np.float32).tobytes())
    cfg = dict(data_sha1=h.hexdigest(), n_participants=int(len(np.unique(D["subj"]))), n_trials=int(len(T["unit"])),
               n_windows=int(len(D["y"])), n_features=int(D["X"].shape[1]), trees=int(a.trees),
               evals="random: StratifiedKFold(5, shuffle, seed 0) on permuted labels; cross: KFold(10, shuffle, seed 0) over participants",
               classifier="RandomForest(min_samples_leaf=2, random_state=0)", rng="default_rng([scheme index, permutation index])")
    cfg_path = os.path.splitext(out)[0] + "_config.json"
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path, encoding="utf-8"))
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v}
        if diff: raise SystemExit(f"[중단] 기존 결과({out})와 자료 또는 설정이 다릅니다: {diff}\n다른 --out 이름을 쓰거나 기존 결과를 옮긴 뒤 다시 실행하세요.")
    else:
        if os.path.exists(out):                                # 설정 파일이 없던 예전 결과: CSV에 적힌 규모와 트리 수를 대조
            for r in csv.DictReader(open(out, encoding="utf-8")):
                got = (int(r["n_participants"]), int(r["n_trials"]), int(r["n_windows"]), int(r["trees"]))
                exp = (cfg["n_participants"], cfg["n_trials"], cfg["n_windows"], cfg["trees"])
                if got != exp: raise SystemExit(f"[중단] 기존 결과의 규모·트리 수 {got}가 현재 실행 {exp}과 다릅니다.")
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    done = {}
    flag = os.path.splitext(out)[0] + "_runc_v2.flag"      # runc 표집 방식을 바꾸었으므로 예전 runc 행은 한 번 지운다
    if os.path.exists(out) and not os.path.exists(flag):
        rows = list(csv.reader(open(out, encoding="utf-8")))
        kept = [r for r in rows if not (r and r[0] == "runc")]
        if len(kept) != len(rows):
            csv.writer(open(out, "w", newline="", encoding="utf-8")).writerows(kept)
            print(f"[INFO] 예전 방식으로 계산한 runc 행 {len(rows) - len(kept)}개를 지우고 다시 계산합니다.")
    open(flag, "w").write("runc: exact uniform sampling\n")
    if os.path.exists(out):
        for r in csv.DictReader(open(out, encoding="utf-8")):
            done[(r["scheme"], r["eval"], int(r["perm"]))] = float(r["acc"])
    else:
        csv.writer(open(out, "w", newline="", encoding="utf-8")).writerow(["scheme", "eval", "perm", "acc", "n_participants", "n_trials", "n_windows", "trees"])
    f = open(out, "a", newline="", encoding="utf-8"); w = csv.writer(f)
    meta = [len(np.unique(D["subj"])), len(T["unit"]), len(D["y"]), a.trees]
    def rec(key, val):
        done[key] = val; w.writerow(list(key) + [f"{val:.6f}"] + meta); f.flush()
    for ev in EVALS:                                     # perm = -1 은 관측값
        if ("observed", ev, -1) not in done:
            rec(("observed", ev, -1), score(D, D["y"], ev, a.trees))
        print(f"[관측] {ev}: {done[('observed', ev, -1)]:.4f}", flush=True)
    for scheme in a.schemes:
        for b in range(B):
            rng = np.random.default_rng([SCHEMES.index(scheme), b])
            yT = permute(T, scheme, rng)
            for ev in EVALS:
                if (scheme, ev, b) in done: continue
                rec((scheme, ev, b), score(D, yT[pos], ev, a.trees))
            if (b + 1) % 10 == 0 or b == B - 1:
                print(f"  {scheme}: 순열 {b + 1}/{B}", flush=True)
    f.close()
    summarize(out, B, a.schemes)


def summarize(path, B, schemes):
    with open(path, encoding="utf-8") as fh: R = list(csv.DictReader(fh))
    g = lambda s, e: np.array([float(r["acc"]) for r in R if r["scheme"] == s and r["eval"] == e])
    L = [f"교차 설계 제한 순열 민감도 분석 (참가자 {R[0]['n_participants']}명, 시행 {R[0]['n_trials']}개, 창 {R[0]['n_windows']}개, RF 트리 {R[0]['trees']}개, B = {B})", ""]
    for ev in EVALS:
        obs = g("observed", ev)[0]
        L.append(f"[{ev}] 관측 정확도 {obs:.4f}")
        for s in schemes:
            v = g(s, ev)
            if len(v) != B:
                L.append(f"  {s:5s}: 순열 {len(v)}/{B}개만 완료 - 요약하지 않음 (같은 명령으로 재개하세요)"); continue
            k = int((v >= obs).sum()); p = (1 + k) / (B + 1)
            lo = 0.0 if k == 0 else beta.ppf(0.025, k, B - k + 1); hi = beta.ppf(0.975, k + 1, B - k)
            L.append(f"  {s:5s}: 영분포 평균 {v.mean():.4f} (SD {v.std(ddof=1):.4f}, 95번째 백분위수 {np.percentile(v, 95):.4f}, 최댓값 {v.max():.4f}); "
                     f"p = {p:.3f} [MC 95% {lo:.3f}-{hi:.3f}]")
        L.append("")
    L.append("참고(본문 표 3, all 방식): 무작위 분할 0.607 대 영분포 0.574 (p = 0.005); 참가자 간 0.544 대 0.500 (p = 0.005)")
    txt = "\n".join(L); print(txt)
    open(os.path.splitext(path)[0].replace("_results", "") + "_summary.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="rf_features.npz")
    ap.add_argument("--out", default="restricted_perm_results.csv")
    ap.add_argument("--B", type=int, default=199)
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--schemes", nargs="+", default=SCHEMES, choices=SCHEMES)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest()
    elif a.inspect: inspect(load(a.features, False))
    else: run(a)
