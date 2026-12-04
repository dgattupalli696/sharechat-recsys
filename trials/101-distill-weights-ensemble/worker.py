"""T101: heavier soft-label weights + diverse distilled XGBoost students for a small student ensemble.

Fold students (fold rows hard labels + test rows soft labels from the fold teacher) are scored on the holdout.
Every student is also refit on all labeled rows + test rows (full S025 teacher) and scores the test set.
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/kaggle/working')
import t100_worker as w
from sklearn.metrics import roc_auc_score

w.OUT = Path('/kaggle/working/t101'); w.OUT.mkdir(parents=True, exist_ok=True)

SPECS = {
    'soft2': dict(soft_weight=2.0),
    'soft3': dict(soft_weight=3.0),
    'soft4': dict(soft_weight=4.0),
    'soft3_seed7': dict(soft_weight=3.0, seed=7, subsample=.7, colsample=.4),
    'soft3_extra': dict(soft_weight=3.0, feats='x96+extra'),
    'soft3_d10': dict(soft_weight=3.0, depth=10, eta=.015, colsample=.4, mcw=200),
}
ROUNDS = {'soft3_d10': 2000}


def main():
    t0 = time.monotonic()
    w.prepare()
    fit = np.load(w.CACHE / 'fit.npy'); y = np.load(w.CACHE / 'y.npy')
    fit_rows, hold_rows = np.flatnonzero(fit), np.flatnonzero(~fit)
    test_rows = np.arange(w.NTR, w.NTR + w.NTE)
    y_h = w.FOLD['y_holdout'].astype(int)
    p = {k: w.FOLD[k] for k in w.FOLD.files if k != 'y_holdout'}
    teach = w.teacher_blend(p).astype(np.float32)
    H = len(y_h)
    w.log('teacher_fold_holdout_auc', roc_auc_score(y_h, teach[:H]))
    w.extras(fit_rows)
    tr = np.concatenate([fit_rows, test_rows]); lab = np.concatenate([y[fit_rows], teach[H:]])
    for name, spec in SPECS.items():
        w.xgb_student(f'fold_{name}', tr, lab, eval_rows=hold_rows, y_eval=y_h, n_hard=len(fit_rows),
                      rounds=ROUNDS.get(name, 1200), **spec)
    w.extras(np.arange(w.NTR))
    all_rows = np.concatenate([np.arange(w.NTR), test_rows]); all_lab = np.concatenate([y, w.FULL_TEACHER])
    for name, spec in SPECS.items():
        w.xgb_student(f'full_{name}', all_rows, all_lab, eval_rows=None, y_eval=None, n_hard=w.NTR,
                      rounds=ROUNDS.get(name, 1200), save_test=True, **spec)
    w.log('seconds', time.monotonic() - t0)


if __name__ == '__main__':
    main()
