"""Production subset search: fewest S025 models that keep the 19-model holdout AUC.

Input: T099 fold_preds.npz (each model trained on the primary-fold training rows, scored on the 307,528 holdout rows).
For every subset size k, all subsets are blended with logistic-regression weights on model log-odds.
Weights are fitted on one time-half of the holdout and scored on the other half (both directions, averaged),
so the AUC is never measured on rows used to fit the weights.

    uv run --project final_s025/demo python final_s025/production/subset_search.py path/to/fold_preds.npz
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'demo'))
from predict_s025 import final_blend, ORDER  # noqa: E402

# Seconds to score all 1,037,090 test rows on an M1 CPU (8 threads), from final_s025/demo/outputs/full-run.log.
CPU_SECONDS = {
    'tabm32': 155.1, 'tabm8': 56.3, 'dcn32': 47.0, 'lightgbm': 6.3,
    't062_d12_r0': 7.4, 't066_d12_r1': 7.3, 't066_d6_r0': 3.0, 't066_d6_r1': 3.1, 't087_duration': 7.1,
    't087_compact': 6.6, 't087_paired': 10.1, 't087_learned': 8.5, 't087_random': 8.1, 't096_xgb_d6': 3.6,
    't087_gated': 6.4, 't087_quantile': 33.3, 't096_q_tabm_s42': 471.2, 't096_q_tabm_s43': 312.4, 't096_dcnv2_r64_s42': 72.8,
}
LABEL = {
    'tabm32': 'TabM k32', 'tabm8': 'TabM k8', 'dcn32': 'DCNv2 r32', 'lightgbm': 'LightGBM',
    't062_d12_r0': 'XGB d12', 't066_d12_r1': 'XGB d12 rich', 't066_d6_r0': 'XGB d6', 't066_d6_r1': 'XGB d6 rich',
    't087_duration': 'XGB duration', 't087_compact': 'XGB compact', 't087_paired': 'XGB rotations',
    't087_learned': 'XGB learned landmarks', 't087_random': 'XGB random landmarks', 't096_xgb_d6': 'XGB 1,240 features',
    't087_gated': 'Gated MLP', 't087_quantile': 'Quantile MLP', 't096_q_tabm_s42': 'Quantile TabM s42',
    't096_q_tabm_s43': 'Quantile TabM s43', 't096_dcnv2_r64_s42': 'DCNv2 r64',
}


def cross_fit_auc(z, y, halves):
    scores = []
    for a, b in (halves, halves[::-1]):
        m = LogisticRegression(C=1e4, max_iter=500).fit(z[a], y[a])
        scores.append(roc_auc_score(y[b], z[b] @ m.coef_[0]))
    return float(np.mean(scores))


def main(path, max_k=6, top=5, pool=None, tag=''):
    pool = pool or ORDER
    f = np.load(path)
    y = f['y_holdout'].astype(int)
    h = len(y)
    p = {k: f[k][:h].astype(np.float64) for k in ORDER}
    z = {k: logit(np.clip(v, 1e-6, 1 - 1e-6)) for k, v in p.items()}
    halves = (np.arange(h) < h // 2, np.arange(h) >= h // 2)   # holdout rows are in time order

    full = final_blend(p)
    ref_cf = float(np.mean([roc_auc_score(y[s], full[s]) for s in halves]))
    out = {'holdout_rows': h, 'full_19_blend_auc': roc_auc_score(y, full), 'full_19_blend_half_mean_auc': ref_cf,
           'single': {k: roc_auc_score(y, v) for k, v in p.items()}, 'by_size': {}}
    allz = np.column_stack([z[k] for k in ORDER])
    out['all_19_refit_weights_auc'] = cross_fit_auc(allz, y, halves)
    print(f"19-model S025 blend: {out['full_19_blend_auc']:.6f} (half-mean {ref_cf:.6f}); 19 refit LR weights: {out['all_19_refit_weights_auc']:.6f}")

    beam = []
    for k in range(1, max_k + 1):
        # sizes 1-2: every subset; larger sizes: extend the best 12 subsets of the previous size (beam search)
        cands = (set(itertools.combinations(pool, k)) if k <= 2 else
                 {tuple(sorted(set(cb) | {m}, key=ORDER.index)) for _, cb in beam for m in pool if m not in cb})
        rows = []
        for combo in cands:
            zz = np.column_stack([z[c] for c in combo])
            auc = roc_auc_score(y, zz[:, 0]) if k == 1 else cross_fit_auc(zz, y, halves)
            rows.append((auc, combo))
        rows.sort(reverse=True)
        beam = rows[:12]
        out['by_size'][k] = [{'auc': a, 'keys': list(cb), 'gap_vs_19': a - ref_cf, 'models': [LABEL[c] for c in cb],
                              'cpu_seconds_full_test': round(sum(CPU_SECONDS[c] for c in cb), 1)} for a, cb in rows[:top]]
        best = out['by_size'][k][0]
        print(f"k={k}: {best['auc']:.6f} (gap {best['gap_vs_19']:+.6f}) {best['models']} CPU {best['cpu_seconds_full_test']}s")

    dest = HERE / f'subset_results{tag}.json'
    dest.write_text(json.dumps(out, indent=1) + '\n')
    print('Saved', dest)


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'trees':
        main(sys.argv[1], pool=[k for k in ORDER if k == 'lightgbm' or k.startswith(('t062', 't066', 't087_d', 't087_c', 't087_p', 't087_l', 't087_r', 't096_xgb'))], tag='_trees')
    else:
        main(sys.argv[1])
