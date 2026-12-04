"""Build production-variant test submissions for late scoring.

* 6-model blend: the best 6-model subset from subset_search.py. Logistic-regression weights on model log-odds are fitted
  on the fold holdout predictions (T099), then applied to the full-data models' test scores.
* Distilled student: the T099 single XGBoost (depth 8) trained on fold rows + teacher soft labels on test rows.

    cd final_s025/demo && uv run python ../production/make_variants.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent / 'demo'
ROOT = HERE.parents[1]
sys.path[:0] = [str(DEMO), str(DEMO / 'src'), str(DEMO / 'src' / 't021')]
from predict_s025 import load_reference, write_submission  # noqa: E402

T099 = ROOT / 'artifacts' / 'kaggle-t099' / 't099'
DATA = ROOT / 'data'
OUT = DEMO / 'outputs'


def lg(p):
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6))


def six_model():
    best = json.loads((HERE / 'subset_results.json').read_text())['by_size']['6'][0]
    keys = best['keys']
    f = np.load(T099 / 'fold_preds.npz')
    y = f['y_holdout'].astype(int)
    h = len(y)
    m = LogisticRegression(C=1e4, max_iter=1000).fit(np.column_stack([lg(f[k][:h]) for k in keys]), y)
    ref = load_reference()
    pred = expit(np.column_stack([lg(ref[k]) for k in keys]) @ m.coef_[0] + m.intercept_[0])
    return keys, dict(zip(keys, m.coef_[0].round(4).tolist())), pred


def student(rounds=1600, threads=8):
    import xgboost as xgb
    import t092_worker as base92
    b = xgb.Booster(); b.load_model(str(T099 / 'student_distill_d8.ubj')); b.set_param({'nthread': threads})
    pf = pq.ParquetFile(DATA / 'test.parquet')
    num_cols = base92.numeric_cols(pl.scan_parquet(DATA / 'test.parquet').collect_schema())
    feat_s = pred_s = 0.0
    out = []
    t_all = time.perf_counter()
    for batch in pf.iter_batches(batch_size=65536):
        raw = pl.from_arrow(batch).drop('request_id')
        t = time.perf_counter(); x = base92.super_features(raw, num_cols).astype('f4'); feat_s += time.perf_counter() - t
        t = time.perf_counter(); out.append(b.inplace_predict(x, iteration_range=(0, rounds))); pred_s += time.perf_counter() - t
    total = time.perf_counter() - t_all
    pred = np.concatenate(out)
    # Single-row latency
    one = x[:1]
    t = time.perf_counter()
    for _ in range(200):
        b.inplace_predict(one, iteration_range=(0, rounds))
    row_ms = (time.perf_counter() - t) / 200 * 1000
    return pred, {'feature_seconds': feat_s, 'predict_seconds': pred_s, 'total_seconds_incl_parquet': total,
                  'single_row_predict_ms': row_ms, 'rounds': rounds, 'threads': threads}


def main():
    ids = pl.read_csv(DATA / 'sample_submission.csv')['id'].to_numpy()
    keys, weights, p6 = six_model()
    print('6-model weights:', weights)
    write_submission(ids, p6, OUT / 'submission-6model.csv')
    ps, timing = student()
    print('Distilled student timing:', timing)
    write_submission(ids, ps, OUT / 'submission-distilled-d8.csv')
    (HERE / 'variants.json').write_text(json.dumps({'six_model': {'models': keys, 'logit_weights': weights},
                                                    'distilled_d8': timing}, indent=1) + '\n')


if __name__ == '__main__':
    main()
