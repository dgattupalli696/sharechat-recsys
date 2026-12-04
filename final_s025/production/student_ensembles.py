"""Score small ensembles of distilled XGBoost students on the fold holdout (T101).

Students are averaged with equal weights in log-odds space (no fitted weights), so only the choice of
members is made on the holdout. Optionally writes the full-data test submission for a chosen combination.

    cd final_s025/demo && uv run python ../production/student_ensembles.py               # report
    cd final_s025/demo && uv run python ../production/student_ensembles.py soft3 soft3_d10  # + write submission
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T101 = ROOT / 'artifacts' / 'kaggle-t101' / 't101'
FOLD = ROOT / 'artifacts' / 'kaggle-t099' / 't099' / 'fold_preds.npz'
TEACHER = 0.8424018


def lg(p):
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6))


def main(chosen):
    y = np.load(FOLD)['y_holdout'].astype(int)
    names = sorted(p.name[5:-12] for p in T101.glob('fold_*_holdout.npy'))
    z = {n: lg(np.load(T101 / f'fold_{n}_holdout.npy')) for n in names}
    rows = []
    for k in (1, 2, 3):
        for combo in itertools.combinations(names, k):
            auc = roc_auc_score(y, np.mean([z[c] for c in combo], axis=0))
            rows.append({'models': list(combo), 'n': k, 'auc': auc, 'gap_vs_teacher': auc - TEACHER})
    rows.sort(key=lambda r: -r['auc'])
    for k in (1, 2, 3):
        print(f'--- {k} student(s)')
        for r in [r for r in rows if r['n'] == k][:4]:
            print(f"  {r['auc']:.6f}  gap {r['gap_vs_teacher']:+.6f}  {r['models']}")
    (HERE / 'student_ensembles.json').write_text(json.dumps(rows, indent=1) + '\n')
    if chosen:
        ids = pl.read_csv(ROOT / 'data' / 'sample_submission.csv')['id']
        pred = expit(np.mean([lg(np.load(T101 / f'full_{c}_test.npy')) for c in chosen], axis=0))
        dest = HERE.parent / 'demo' / 'outputs' / f"submission-students-{'+'.join(chosen)}.csv"
        pl.DataFrame({'id': ids, 'watched': pred}).write_csv(dest)
        print('Wrote', dest, pred.mean())


if __name__ == '__main__':
    main(sys.argv[1:])
