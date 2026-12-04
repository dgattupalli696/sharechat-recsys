"""Single-request latency of the three serving options (S025 19 models, best 6 models, distilled XGBoost).

Scores real test rows one request at a time (batch of 1) and in batches of 1,000, on CPU.
Tree and neural models are timed in separate processes (their OpenMP runtimes conflict on macOS);
per-request latency of an option = features + sum of its models (sequential, one thread pool).

    cd final_s025/demo && uv run python ../production/latency.py
"""
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
DEMO = HERE.parent / 'demo'
ROOT = HERE.parents[1]
sys.path[:0] = [str(DEMO), str(DEMO / 'src'), str(DEMO / 'src' / 't021')]

import numpy as np
import polars as pl
import pyarrow.parquet as pq

DATA = ROOT / 'data'
SIX = ['t066_d6_r0', 't087_paired', 't096_xgb_d6', 't087_quantile', 't096_q_tabm_s43', 't096_dcnv2_r64_s42']
REPS = 200


def rows(n):
    b = next(pq.ParquetFile(DATA / 'test.parquet').iter_batches(batch_size=n))
    return pl.from_arrow(b).drop('request_id')


def measure(fn, frames):
    fn(frames[0])  # warm-up
    t = []
    for f in frames:
        s = time.perf_counter(); fn(f); t.append(time.perf_counter() - s)
    return float(np.median(t) * 1000), float(np.percentile(t, 99) * 1000)


def worker(part, threads):
    import t092_worker as base92
    from predict_s025 import TreeScorer, NeuralScorer
    num_cols = base92.numeric_cols(pl.scan_parquet(DATA / 'test.parquet').collect_schema())
    big = rows(1000)
    singles = [big.slice(i, 1) for i in range(REPS)]
    res = {}
    if part == 'student':
        import xgboost as xgb
        b = xgb.Booster(); b.load_model(str(ROOT / 'artifacts/kaggle-t099/t099/student_distill_d8.ubj')); b.set_param({'nthread': threads})
        feat = lambda f: base92.super_features(f, num_cols).astype('f4')
        res['features'] = measure(feat, singles)
        xs = [feat(f) for f in singles]
        it = iter(xs * 2)
        res['student_distill_d8'] = measure(lambda _: b.inplace_predict(next(it)), singles)
        s = time.perf_counter(); b.inplace_predict(feat(big)); res['batch1000_ms'] = (time.perf_counter() - s) * 1000
        return res
    scorer = (TreeScorer if part == 'trees' else NeuralScorer)(threads)
    per = {}
    for f in [singles[0]] + singles:   # first call warms up
        timing = {}
        scorer.score(f, num_cols, timing)
        for k, v in timing.items():
            per.setdefault(k, []).append(v * 1000)
    res = {k: (float(np.median(v[1:])), float(np.percentile(v[1:], 99))) for k, v in per.items()}
    timing = {}
    s = time.perf_counter(); scorer.score(big, num_cols, timing); res['batch1000_ms'] = (time.perf_counter() - s) * 1000
    res['batch1000_parts_ms'] = {k: v * 1000 for k, v in timing.items()}
    return res


def main(threads=8):
    out = {}
    for part in ('trees', 'neural', 'student'):
        r = subprocess.run([sys.executable, __file__, '--worker', part, str(threads)], capture_output=True, text=True, check=True)
        out[part] = json.loads(r.stdout.strip().splitlines()[-1])
    tr, ne, st = out['trees'], out['neural'], out['student']
    models = {**{k: v for k, v in tr.items() if not k.startswith(('features', 'batch'))},
              **{k: v for k, v in ne.items() if not k.startswith(('features', 'batch'))}}
    def one_request(keys, feats):
        return sum(models[k][0] for k in keys) + sum(feats)
    all19 = one_request(models, [tr['features (trees)'][0], ne['features (neural)'][0]])
    six = one_request(SIX, [tr['features (trees)'][0], ne['features (neural)'][0]])
    stu = st['features'][0] + st['student_distill_d8'][0]
    def batch(keys, include_t021):
        parts = {**tr['batch1000_parts_ms'], **ne['batch1000_parts_ms']}
        return sum(parts[k] for k in keys) + parts['features (trees)'] + parts['features (neural)']
    summary = {
        'S025 (19 models)': {'single_request_ms_p50': all19, 'per_row_ms_in_batch_1000': (tr['batch1000_ms'] + ne['batch1000_ms']) / 1000},
        'Best 6 models': {'single_request_ms_p50': six, 'per_row_ms_in_batch_1000': batch(SIX, False) / 1000},
        'Distilled XGBoost': {'single_request_ms_p50': stu, 'per_row_ms_in_batch_1000': st['batch1000_ms'] / 1000},
        'per_model_single_row_ms_p50_p99': models,
        'features_single_row_ms_p50': {'trees': tr['features (trees)'][0], 'neural': ne['features (neural)'][0], 'student': st['features'][0]},
        'threads': threads, 'cpu': 'Apple M1 (8 cores)',
    }
    (HERE / 'latency.json').write_text(json.dumps(summary, indent=1) + '\n')
    for k in ('S025 (19 models)', 'Best 6 models', 'Distilled XGBoost'):
        v = summary[k]
        print(f"{k:<20} single request p50 {v['single_request_ms_p50']:7.1f} ms   in batches of 1,000: {v['per_row_ms_in_batch_1000']:.3f} ms/row")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        print(json.dumps(worker(sys.argv[2], int(sys.argv[3]))))
    else:
        main()
