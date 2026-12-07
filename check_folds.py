# -*- coding: utf-8 -*-
"""
RF 통합 시행 분할과 신경망 시행 단위 분할이 '같은 시행 ID 목록'을 썼는지 확인하고,
겹별 참가자·시행·윈도우 수를 기록으로 남긴다. (학습 없음, 몇 초)

확인 내용
  1) 두 캐시(신경망용 eegmmidb_windows.npz, RF용 rf_features.npz)의 윈도우 순서·참가자·시행 ID·레이블·런이 같은지
  2) 시드 0, 1, 2에서 dl_eval_schemes.folds(..., "trial", seed)가 두 캐시에서 같은 시험 시행 ID 목록을 주는지
  3) 신경망 결과 CSV의 (시드, 겹, 참가자)별 윈도우 수가 이 분할과 일치하는지
     (결과 CSV가 실제로 이 분할로 만들어졌는지에 대한 확인)
출력: fold_check.txt, fold_counts.csv  -> 두 파일을 보관하고 대화창에 올려 주세요.

사용법 (dl_eval_schemes.py와 같은 폴더)
  python check_folds.py --dl_csv dl_schemes_results_v2.csv
"""
import argparse, csv, hashlib, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import dl_eval_schemes as de

ap = argparse.ArgumentParser()
ap.add_argument("--dl_cache", default="eegmmidb_windows.npz")
ap.add_argument("--rf_cache", default="rf_features.npz")
ap.add_argument("--dl_csv", default="dl_schemes_results.csv")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
a = ap.parse_args()

A = np.load(a.dl_cache); B = np.load(a.rf_cache)
out, ok = [], True
def say(flag, msg):
    global ok
    ok = ok and flag
    out.append(("[일치] " if flag else "[불일치] ") + msg)

for k in ["subj", "unit", "y", "run"]:
    say(len(A[k]) == len(B[k]) and bool((A[k] == B[k]).all()), f"캐시 배열 '{k}' (윈도우 {len(A[k]):,}개)")
say(bool(np.allclose(A["t"], B["t"])), "캐시 배열 't' (윈도우 시작 시각)")

DA = {k: A[k] for k in ["y", "subj", "unit", "t", "L", "run"]}; DB = {k: B[k] for k in ["y", "subj", "unit", "t", "L", "run"]}
ia = np.where(de.design_mask(DA, "interleaved"))[0]; ib = np.where(de.design_mask(DB, "interleaved"))[0]
dl = {}
if os.path.exists(a.dl_csv):
    for r in csv.DictReader(open(a.dl_csv, encoding="utf-8")):
        if r["design"] == "interleaved" and r["scheme"] == "trial":
            dl.setdefault((r["model"], int(r["seed"]), int(r["fold"]), r["participant"]), int(r["n"]))
else:
    out.append(f"[주의] 신경망 결과 CSV({a.dl_csv})가 없어 3)은 건너뜀")

rows = []
for seed in a.seeds:
    fa = de.folds(DA, ia, "trial", seed); fb = de.folds(DB, ib, "trial", seed)
    for k, ((tra, tea), (trb, teb)) in enumerate(zip(fa, fb)):
        ua, ub = np.unique(DA["unit"][tea]), np.unique(DB["unit"][teb])
        same = len(ua) == len(ub) and bool((ua == ub).all()) and bool((tea == teb).all())
        h = hashlib.sha1(ua.astype(np.int64).tobytes()).hexdigest()[:12]
        leak = bool(set(DA["unit"][tra]) & set(ua))
        say(same and not leak, f"시드 {seed} 겹 {k}: 시험 시행 {len(ua):,}개, 윈도우 {len(tea):,}개, 시행 ID 해시 {h}")
        rows.append([seed, k, len(np.unique(DA['subj'][tea])), len(ua), len(tea), len(np.unique(DA['subj'][tra])), len(np.unique(DA['unit'][tra])), len(tra), h])
        if dl:
            for model in sorted({m for m, *_ in dl}):
                bad = 0
                for s in np.unique(DA["subj"][tea]):
                    n = int((DA["subj"][tea] == s).sum())
                    if dl.get((model, seed, k, f"S{int(s):03d}")) != n: bad += 1
                say(bad == 0, f"    신경망 결과 CSV({model}) 참가자별 윈도우 수" + ("" if bad == 0 else f" - {bad}명 불일치"))

with open("fold_counts.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["seed", "fold", "test_participants", "test_trials", "test_windows", "train_participants", "train_trials", "train_windows", "test_trial_id_sha1"])
    w.writerows(rows)
out.append(""); out.append("결론: " + ("RF와 신경망은 같은 시행 ID 목록으로 나뉘었습니다." if ok else "불일치가 있습니다. 위 항목을 확인하세요."))
txt = "\n".join(out); print(txt)
open("fold_check.txt", "w", encoding="utf-8").write(txt + "\n")
