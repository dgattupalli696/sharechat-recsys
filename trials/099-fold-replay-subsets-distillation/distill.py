"""T099 distillation: single XGBoost students on 1,240 row-only features.

Teacher = the fold-trained 19-model S025 blend. Students train on the primary-fold training rows
(hard labels) plus the 1,037,090 unlabeled test rows labelled with the teacher's probability
(soft labels). Holdout rows are never used for training. All scores are on the 307,528 holdout rows.
"""
import gc, json, time
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

OUT = Path('/kaggle/working/t099')
ART = OUT / 'fold_artifacts'
CACHE = Path('/kaggle/temp/t099/cache')
N, H, T = 1230110, 307528, 1037090
T021_WEIGHTS = {'tabm32': .45, 'tabm8': .225, 'dcn32': .225, 'lightgbm': .1}
NAMES = ['t062_d12_r0', 't066_d12_r1', 't066_d6_r0', 't066_d6_r1', 't087_duration', 't087_compact', 't087_paired',
         't087_learned', 't087_random', 't087_gated', 't087_quantile', 't096_xgb_d6', 't096_q_tabm_s42',
         't096_q_tabm_s43', 't096_dcnv2_r64_s42']


def blend_s024(q, quantile, paired, learned, random):
    w = np.r_[np.r_[.5 * .83125, np.repeat(.125 * .83125, 4), .11875, .05] * .833, .167]
    b = .25 * (q @ w) + .75 * expit(logit(np.clip(q, 1e-8, 1 - 1e-8)) @ w)
    return .95 * (.9 * (.95 * b + .05 * quantile) + .1 * paired) + .025 * (learned + random)


def final_blend(p):
    t021 = sum(w * p[k].astype(np.float64) for k, w in T021_WEIGHTS.items())
    q = np.column_stack([t021, p['t062_d12_r0'], p['t066_d12_r1'], p['t066_d6_r0'], p['t066_d6_r1'],
                         p['t087_duration'], p['t087_gated'], p['t087_compact']]).astype(np.float64)
    s024 = blend_s024(q, p['t087_quantile'], p['t087_paired'], p['t087_learned'], p['t087_random'])
    def lg(a): return logit(np.clip(np.asarray(a, dtype=np.float64), 1e-6, 1 - 1e-6))
    qt = .5 * (p['t096_q_tabm_s42'] + p['t096_q_tabm_s43'])
    return expit((7 * lg(s024) + 2 * lg(p['t096_xgb_d6']) + lg(qt) + lg(p['t096_dcnv2_r64_s42'])) / 11)


def main():
    import cupy as cp
    import xgboost as xgb
    t0 = time.monotonic()
    y_h = np.load(OUT / 'y_holdout.npy')
    comp = np.load(OUT / 't021' / 'test-component-predictions.npz')
    p = {k: comp[k].astype(np.float32) for k in T021_WEIGHTS}
    p.update({k: np.load(ART / 'preds' / f'{k}.npy') for k in NAMES})
    assert all(v.shape == (H + T,) for v in p.values())
    np.savez_compressed(OUT / 'fold_preds.npz', y_holdout=y_h, **p)
    teacher = final_blend(p)
    res = {'holdout_auc': {k: roc_auc_score(y_h, v[:H]) for k, v in p.items()}}
    res['holdout_auc']['S025_blend'] = roc_auc_score(y_h, teacher[:H])
    print(json.dumps(res, indent=1), flush=True)

    x = np.load(CACHE / 'x96.npy', mmap_mode='r')          # rows: fold train N, then holdout H, then test T
    y = np.load(CACHE / 'y.npy').astype(np.float32)
    assert x.shape[0] == N + H + T and len(y) == N
    soft = teacher[H:].astype(np.float32)

    def train(rows_soft, depth, eta, rounds, name):
        order = [(0, N, None)] + ([(N + H, N + H + T, soft)] if rows_soft else [])
        class It(xgb.DataIter):
            def __init__(self): self.reset(); super().__init__()
            def reset(self): self.blocks = [(a, b, lab, s) for a, b, lab in order for s in range(a, b, 8192)]; self.k = 0
            def next(self, input_data):
                if self.k >= len(self.blocks): return False
                a, b, lab, s = self.blocks[self.k]; self.k += 1; e = min(b, s + 8192)
                ly = y[s:e] if lab is None else lab[s - a:e - a]
                input_data(data=cp.asarray(x[s:e]), label=cp.asarray(ly)); return True
        params = dict(objective='binary:logistic', tree_method='hist', device='cuda', max_depth=depth, eta=eta, subsample=.8,
                      colsample_bytree=.5, colsample_bynode=.5, min_child_weight=100, reg_lambda=20, gamma=1, max_bin=127, seed=42, nthread=4)
        t = time.monotonic()
        dm = xgb.QuantileDMatrix(It(), max_bin=127, nthread=4)
        model = xgb.train(params, dm, rounds)
        del dm; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        model.save_model(str(OUT / f'student_{name}.ubj'))
        out = {}
        for r in sorted({rounds // 2, (3 * rounds) // 4, rounds}):
            ph = np.concatenate([cp.asnumpy(model.inplace_predict(cp.asarray(x[i:min(N + H, i + 8192)]), iteration_range=(0, r)))
                                 for i in range(N, N + H, 8192)])
            out[r] = roc_auc_score(y_h, ph)
        np.save(OUT / f'student_{name}_holdout.npy', ph.astype(np.float32))
        res[f'student_{name}'] = {'auc_by_rounds': out, 'soft_test_rows': bool(rows_soft), 'depth': depth, 'eta': eta,
                                  'train_seconds': time.monotonic() - t}
        print(name, res[f'student_{name}'], flush=True)
        (OUT / 'results.json').write_text(json.dumps(res, indent=1) + '\n')

    train(False, 8, .025, 1600, 'hard_d8')
    train(True, 8, .025, 1600, 'distill_d8')
    train(True, 10, .02, 2400, 'distill_d10')
    res['seconds'] = time.monotonic() - t0
    (OUT / 'results.json').write_text(json.dumps(res, indent=1) + '\n')
    print('DISTILL DONE', res['seconds'], flush=True)


if __name__ == '__main__':
    main()
