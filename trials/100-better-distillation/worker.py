"""T100: better distilled students for S025 (goal: single fast model close to the 19-model AUC).

Teacher (fold): T099 19-model S025 blend, trained on primary-fold rows only, scored on holdout + test.
Teacher (full): S025 full-data blend on test rows (dataset sharechat-s025-teacher).
Fold students train on fold rows (hard labels) + test rows (soft teacher labels); scored on the 307,528 holdout rows.
The best XGBoost recipe is then refit on all 1,537,638 labeled rows + test rows (full teacher) for a late submission.
"""
import gc, json, os, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

sys.path.insert(0, '/kaggle/working')
import t092_worker as base92
import rot83, land86

OUT = Path('/kaggle/working/t100'); OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path('/kaggle/temp/t100'); CACHE.mkdir(parents=True, exist_ok=True)
SRC = next(p.parent for p in Path('/kaggle/input').rglob('train.parquet') if (p.parent / 'sample_submission.csv').is_file())
FOLD = np.load(next(Path('/kaggle/input').rglob('fold_preds.npz')))
FULL_TEACHER = np.load(next(Path('/kaggle/input').rglob('s025_test.npy'))).astype(np.float32)
CUT = datetime(2026, 10, 28, 8, 6, 52, 397000)
NTR, NTE = 1537638, 1037090
KEEP_DENSE = np.r_[np.arange(0, 584), np.arange(584 + 448, 1240)]
RES = {}


def log(k, v):
    RES[k] = v
    (OUT / 'results.json').write_text(json.dumps(RES, indent=1, default=float) + '\n')
    print(k, json.dumps(v, default=float), flush=True)


def teacher_blend(p):
    from scipy.special import expit, logit
    W = {'tabm32': .45, 'tabm8': .225, 'dcn32': .225, 'lightgbm': .1}
    t021 = sum(w * p[k].astype(np.float64) for k, w in W.items())
    q = np.column_stack([t021, p['t062_d12_r0'], p['t066_d12_r1'], p['t066_d6_r0'], p['t066_d6_r1'],
                         p['t087_duration'], p['t087_gated'], p['t087_compact']]).astype(np.float64)
    w = np.r_[np.r_[.5 * .83125, np.repeat(.125 * .83125, 4), .11875, .05] * .833, .167]
    b = .25 * (q @ w) + .75 * expit(logit(np.clip(q, 1e-8, 1 - 1e-8)) @ w)
    s024 = .95 * (.9 * (.95 * b + .05 * p['t087_quantile']) + .1 * p['t087_paired']) + .025 * (p['t087_learned'] + p['t087_random'])
    lg = lambda a: logit(np.clip(np.asarray(a, dtype=np.float64), 1e-6, 1 - 1e-6))
    qt = .5 * (p['t096_q_tabm_s42'] + p['t096_q_tabm_s43'])
    return expit((7 * lg(s024) + 2 * lg(p['t096_xgb_d6']) + lg(qt) + lg(p['t096_dcnv2_r64_s42'])) / 11)


def prepare():
    schema = pl.scan_parquet(SRC / 'train.parquet').collect_schema()
    num_cols = base92.numeric_cols(schema)
    assert len(num_cols) == 584
    fields = ['feature1'] + num_cols + base92.VEC_COLS
    x = np.lib.format.open_memmap(CACHE / 'x96.npy', mode='w+', dtype='f4', shape=(NTR + NTE, 1240))
    xv = np.lib.format.open_memmap(CACHE / 'vec.npy', mode='w+', dtype='f4', shape=(NTR + NTE, 14 * 34))
    off = 0
    for split, n in [('train', NTR), ('test', NTE)]:
        for b in pq.ParquetFile(SRC / f'{split}.parquet').iter_batches(columns=fields, batch_size=16384):
            f = pl.from_arrow(b); z = base92.super_features(f, num_cols)
            v = z[:, 584:584 + 448].reshape(len(f), 14, 32); nr = np.linalg.norm(v, axis=2)
            xv[off:off + len(f)] = np.concatenate([v / np.maximum(nr[:, :, None], 1e-6), np.log1p(nr)[:, :, None],
                                                   (nr > 1e-6).astype('f4')[:, :, None]], axis=2).reshape(len(f), -1)
            x[off:off + len(f)] = z; off += len(f)
    assert off == NTR + NTE
    meta = pl.read_parquet(SRC / 'train.parquet', columns=['feature1', 'watched'])
    fit = (meta['feature1'] < CUT).to_numpy()
    np.save(CACHE / 'fit.npy', fit); np.save(CACHE / 'y.npy', meta['watched'].to_numpy().astype(np.float32))
    cats = []
    tr_f = pl.read_parquet(SRC / 'train.parquet', columns=base92.LOW_CATS); te_f = pl.read_parquet(SRC / 'test.parquet', columns=base92.LOW_CATS)
    for col in base92.LOW_CATS:   # vocabulary from fold-train rows only
        vc = tr_f.filter(pl.Series(fit))[col].drop_nulls().value_counts(name='cnt')
        if len(vc) > 1000:
            cats.append((np.zeros(NTR + NTE, np.int64), 1)); continue
        tab = vc.filter(pl.col('cnt') >= 10).sort(['cnt', col], descending=[True, False]).select(col).with_row_index('code', offset=1)
        codes = [s.to_frame().join(tab, on=col, how='left', maintain_order='left')['code'].fill_null(0).to_numpy().astype(np.int64)
                 for s in (tr_f[col], te_f[col])]
        cats.append((np.concatenate(codes), len(tab) + 1))
    np.save(CACHE / 'cats.npy', np.column_stack([c for c, _ in cats])); (CACHE / 'cards.json').write_text(json.dumps([k for _, k in cats]))
    print('prepared', flush=True)


def extras(idx_fit_rows):
    """Embedding match features (rotations + learned landmarks) fitted on the given training rows only."""
    x = np.load(CACHE / 'x96.npy', mmap_mode='r')
    vec = lambda a, b: np.asarray(x[a:b, 584:584 + 448]).reshape(b - a, 14, 32)
    samp = np.sort(np.random.default_rng(42).choice(idx_fit_rows, 32768, replace=False))
    sv = np.asarray(x[samp, 584:584 + 448]).reshape(-1, 14, 32)
    rs = rot83.learn(sv, np.arange(len(sv)), False); ls = land86.learn(sv, np.arange(len(sv)), 'learned')
    e = np.lib.format.open_memmap(CACHE / 'extra.npy', mode='w+', dtype='f4', shape=(NTR + NTE, 60 + 72))
    for a in range(0, NTR + NTE, 65536):
        b = min(NTR + NTE, a + 65536); v = vec(a, b)
        e[a:b] = np.column_stack([rot83.apply(v, rs), land86.apply(v, ls)])
    e.flush()


def xgb_student(name, train_rows, labels, eval_rows, y_eval, feats='x96', depth=8, eta=.025, rounds=1600,
                soft_weight=1.0, n_hard=None, colsample=.5, mcw=100, save_test=False, seed=42, subsample=.8):
    import cupy as cp, xgboost as xgb
    x = np.load(CACHE / 'x96.npy', mmap_mode='r')
    e = np.load(CACHE / 'extra.npy', mmap_mode='r') if feats == 'x96+extra' else None
    def get(ix):
        a = np.asarray(x[ix]); return np.column_stack([a, np.asarray(e[ix])]) if e is not None else a
    w = np.ones(len(train_rows), np.float32)
    if n_hard is not None: w[n_hard:] = soft_weight
    class It(xgb.DataIter):
        def __init__(self): self.reset(); super().__init__()
        def reset(self): self.i = 0
        def next(self, input_data):
            if self.i >= len(train_rows): return False
            s = slice(self.i, self.i + 16384); self.i += 16384
            input_data(data=cp.asarray(get(train_rows[s])), label=cp.asarray(labels[s]), weight=cp.asarray(w[s])); return True
    params = dict(objective='binary:logistic', tree_method='hist', device='cuda', max_depth=depth, eta=eta, subsample=subsample,
                  colsample_bytree=colsample, colsample_bynode=.5, min_child_weight=mcw, reg_lambda=20, gamma=1, max_bin=127, seed=seed)
    t = time.monotonic()
    dm = xgb.QuantileDMatrix(It(), max_bin=127); model = xgb.train(params, dm, rounds)
    del dm; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    model.save_model(str(OUT / f'{name}.ubj'))
    pred = lambda rows, r: np.concatenate([model.inplace_predict(cp.asarray(get(rows[i:i + 16384])), iteration_range=(0, r)).get()
                                           for i in range(0, len(rows), 16384)])
    res = {'train_seconds': time.monotonic() - t, 'features': feats, 'depth': depth, 'eta': eta, 'soft_weight': soft_weight}
    if y_eval is not None:
        for r in sorted({rounds // 2, 3 * rounds // 4, rounds}):
            p = pred(eval_rows, r); res[f'auc@{r}'] = roc_auc_score(y_eval, p)
        np.save(OUT / f'{name}_holdout.npy', p.astype(np.float32))
    if save_test:
        for r in sorted({rounds // 2, 3 * rounds // 4, rounds}):
            np.save(OUT / (f'{name}_test.npy' if r == rounds else f'{name}_test@{r}.npy'), pred(np.arange(NTR, NTR + NTE), r).astype(np.float32))
    log(name, res)


def tabm_student(name, train_rows, labels, eval_rows, y_eval, epochs=8):
    import torch
    from torch.nn import functional as F
    import t095_worker as base95
    from quantiles81 import fit_quantiles, transform as q_transform
    torch.manual_seed(42); dev = 'cuda'
    x = np.load(CACHE / 'x96.npy', mmap_mode='r'); xv = np.load(CACHE / 'vec.npy', mmap_mode='r')
    cats = np.load(CACHE / 'cats.npy'); cards = json.loads((CACHE / 'cards.json').read_text())
    samp = np.sort(np.random.default_rng(42).choice(train_rows[:np.searchsorted(train_rows, NTR)], 65536, replace=False))
    knots = fit_quantiles(np.asarray(x[samp])[:, KEEP_DENSE].astype('f4'))
    enc = lambda ix: q_transform(np.asarray(x[ix])[:, KEEP_DENSE], knots)
    n = len(train_rows)
    td = torch.empty((n, 792), device=dev, dtype=torch.float16); tv = torch.empty((n, 476), device=dev, dtype=torch.float16)
    for i in range(0, n, 16384):
        ix = train_rows[i:i + 16384]
        td[i:i + len(ix)] = torch.from_numpy(enc(ix)).to(dev, torch.float16); tv[i:i + len(ix)] = torch.from_numpy(np.asarray(xv[ix])).to(dev, torch.float16)
    tc = torch.from_numpy(cats[train_rows]).to(dev); ty = torch.from_numpy(labels.astype('f4')).to(dev)
    model = base95.QuantileTabM(792, 476, cards, width=256, members=32, dropout=0.2, pos_rate=float(labels.mean())).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=4.5e-4, weight_decay=0.015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    t = time.monotonic(); res = {}
    def evaluate():
        model.eval(); ps = []
        with torch.inference_mode():
            for i in range(0, len(eval_rows), 4096):
                ix = eval_rows[i:i + 4096]
                o = model(torch.from_numpy(enc(ix)).to(dev, torch.float16).float(), torch.from_numpy(np.asarray(xv[ix])).to(dev, torch.float16).float(),
                          torch.from_numpy(cats[ix]).to(dev)).sigmoid().mean(dim=1)
                ps.append(o.cpu().numpy())
        model.train(); return np.concatenate(ps)
    for ep in range(1, epochs + 1):
        model.train()
        for j in torch.randperm(n, device=dev).split(1024):
            opt.zero_grad(set_to_none=True)
            lo = model(td[j].float(), tv[j].float(), tc[j])
            F.binary_cross_entropy_with_logits(lo, ty[j].unsqueeze(1).expand_as(lo)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
        if ep >= epochs - 2:
            p = evaluate(); res[f'auc@ep{ep}'] = roc_auc_score(y_eval, p)
            print(name, ep, res[f'auc@ep{ep}'], flush=True)
    np.save(OUT / f'{name}_holdout.npy', p.astype(np.float32))
    torch.save({'state_dict': model.state_dict(), 'cards': cards}, OUT / f'{name}.pt')
    res['train_seconds'] = time.monotonic() - t
    log(name, res)
    del td, tv, tc, ty, model; gc.collect(); torch.cuda.empty_cache()


def main():
    t0 = time.monotonic()
    prepare()
    fit = np.load(CACHE / 'fit.npy'); y = np.load(CACHE / 'y.npy')
    fit_rows, hold_rows = np.flatnonzero(fit), np.flatnonzero(~fit)
    test_rows = np.arange(NTR, NTR + NTE)
    y_h = FOLD['y_holdout'].astype(int); assert np.array_equal(y_h, y[hold_rows].astype(int))
    H = len(y_h)
    p = {k: FOLD[k] for k in FOLD.files if k != 'y_holdout'}
    teach = teacher_blend(p).astype(np.float32)          # fold teacher on holdout + test
    log('teacher_fold_holdout_auc', roc_auc_score(y_h, teach[:H]))
    soft = teach[H:]
    extras(fit_rows)
    tr = np.concatenate([fit_rows, test_rows]); lab = np.concatenate([y[fit_rows], soft]); nh = len(fit_rows)
    E = dict(eval_rows=hold_rows, y_eval=y_h, n_hard=nh)
    xgb_student('d8_base', tr, lab, **E)                                         # = T099 distill_d8
    xgb_student('d8_extra', tr, lab, feats='x96+extra', **E)
    xgb_student('d8_soft2', tr, lab, soft_weight=2.0, **E)
    xgb_student('d8_slow', tr, lab, feats='x96+extra', eta=.012, rounds=3600, **E)
    xgb_student('d10_extra', tr, lab, feats='x96+extra', depth=10, eta=.015, rounds=2400, colsample=.4, mcw=200, **E)
    tabm_student('tabm_student', tr, lab, hold_rows, y_h)
    # pick best XGBoost recipe on holdout and refit it on all labeled rows + test soft labels from the full S025 teacher
    best = max(((k, v) for k, v in RES.items() if k.startswith('d') and isinstance(v, dict)),
               key=lambda kv: max(a for m, a in kv[1].items() if m.startswith('auc@')))
    name, cfg = best; rounds = max((int(m[4:]) for m, a in cfg.items() if m.startswith('auc@')), key=lambda r: cfg[f'auc@{r}'])
    log('best_xgb_recipe', {'name': name, 'rounds': rounds, **cfg})
    spec = {'d8_base': {}, 'd8_extra': dict(feats='x96+extra'), 'd8_soft2': dict(soft_weight=2.0),
            'd8_slow': dict(feats='x96+extra', eta=.012), 'd10_extra': dict(feats='x96+extra', depth=10, eta=.015, colsample=.4, mcw=200)}[name]
    extras(np.arange(NTR))   # refit match features on all labeled rows
    all_rows = np.concatenate([np.arange(NTR), test_rows]); all_lab = np.concatenate([y, FULL_TEACHER])
    xgb_student(f'full_{name}', all_rows, all_lab, eval_rows=None, y_eval=None, n_hard=NTR, rounds=rounds, save_test=True, **spec)
    log('seconds', time.monotonic() - t0)


if __name__ == '__main__':
    main()
