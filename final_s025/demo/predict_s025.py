"""Reproduce the S025 ShareChat RecSys submission on CPU from the saved models.

Every test row is scored on its own: features use only that row, and the 19 model scores
are combined with a fixed per-row formula. No request_id or other rows are used.

Examples (run from final_s025/demo):
    uv run python predict_s025.py                              # default: full test set on a Kaggle GPU -> outputs/submission.csv
    uv run python predict_s025.py --submit                     # same, then make a late submission
    uv run python predict_s025.py --mode local --rows 50000    # 50k rows, all 19 models on this CPU, compared to saved scores
    uv run python predict_s025.py --mode local --rows all      # full test set on this CPU (~22 min on an M1)
    uv run python predict_s025.py --blend-only                 # blend the saved per-model scores only (seconds)
    uv run python predict_s025.py --upload-bundle              # one-off: upload models for remote runs
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'src'), str(HERE / 'src' / 't021')]

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy.special import expit, logit

MODELS = HERE / 'models'
S025 = MODELS / 's025_models'
T021 = MODELS / 't021'
REFERENCE = HERE / 'reference'
TEST_ROWS = 1037090
T021_WEIGHTS = {'tabm32': .45, 'tabm8': .225, 'dcn32': .225, 'lightgbm': .1}
XGB_ARMS = ['t062_d12_r0', 't066_d12_r1', 't066_d6_r0', 't066_d6_r1', 't087_duration', 't087_compact',
            't087_paired', 't087_learned', 't087_random', 't096_xgb_d6']
TREE_MODELS = ['lightgbm', *XGB_ARMS]
NEURAL_MODELS = ['tabm32', 'tabm8', 'dcn32', 't087_gated', 't087_quantile',
                 't096_q_tabm_s42', 't096_q_tabm_s43', 't096_dcnv2_r64_s42']
ORDER = ['tabm32', 'tabm8', 'dcn32', *TREE_MODELS, 't087_gated', 't087_quantile',
         't096_q_tabm_s42', 't096_q_tabm_s43', 't096_dcnv2_r64_s42']
KEEP_DENSE = np.r_[np.arange(0, 584), np.arange(584 + 448, 1240)]


# ---------------------------------------------------------------- blends (pointwise, per row)
def blend_s024(q, quantile, paired, learned, random):
    """S024: hybrid probability/log-odds pooling of 8 base scores, then the quantile MLP and match models."""
    w = np.r_[np.r_[.5 * .83125, np.repeat(.125 * .83125, 4), .11875, .05] * .833, .167]
    b = .25 * (q @ w) + .75 * expit(logit(np.clip(q, 1e-8, 1 - 1e-8)) @ w)
    return .95 * (.9 * (.95 * b + .05 * quantile) + .1 * paired) + .025 * (learned + random)


def blend_s025(s024, xgb_d6, q_tabm_s42, q_tabm_s43, dcnv2_r64):
    """S025: log-odds blend 7/11 S024 + 2/11 XGBoost + 1/11 quantile TabM (2 seeds) + 1/11 DCNv2."""
    def lg(p): return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6))
    q_tabm = 0.5 * (q_tabm_s42 + q_tabm_s43)
    return expit((7 * lg(s024) + 2 * lg(xgb_d6) + lg(q_tabm) + lg(dcnv2_r64)) / 11.0)


def final_blend(p):
    t021 = sum(w * p[k].astype(np.float64) for k, w in T021_WEIGHTS.items())
    q = np.column_stack([t021, p['t062_d12_r0'], p['t066_d12_r1'], p['t066_d6_r0'], p['t066_d6_r1'],
                         p['t087_duration'], p['t087_gated'], p['t087_compact']]).astype(np.float64)
    s024 = blend_s024(q, p['t087_quantile'], p['t087_paired'], p['t087_learned'], p['t087_random'])
    return blend_s025(s024, p['t096_xgb_d6'], p['t096_q_tabm_s42'], p['t096_q_tabm_s43'], p['t096_dcnv2_r64_s42'])


# ---------------------------------------------------------------- row-local features
def row_features(raw, num_cols):
    """Feature views computed from each row alone (no fitted state)."""
    import base62, rich63, t069
    import t092_worker as base92
    x87 = np.column_stack([base62.transform(raw, num_cols), rich63.rich(raw), t069.duration(raw)]).astype('f4')
    z96 = base92.super_features(raw, num_cols).astype('f4')
    return x87, z96


# ---------------------------------------------------------------- worker: tree models
class TreeScorer:
    def __init__(self, threads, device='cpu'):
        import joblib, json
        import lightgbm as lgb
        import xgboost as xgb
        self.threads = threads
        self.xgb = {}
        for arm in XGB_ARMS:
            b = xgb.Booster(); b.load_model(str(S025 / f'{arm}.ubj')); b.set_param({'nthread': threads, 'device': device})
            self.xgb[arm] = b
        self.rot = joblib.load(S025 / 't087_paired_rotations.joblib')
        self.land = {k: joblib.load(S025 / f't087_{k}_landmarks.joblib') for k in ('learned', 'random')}
        self.lgb = lgb.Booster(model_file=str(T021 / 'lightgbm' / 'model.txt'))
        self.lgb_cols = self.lgb.feature_name()
        vocabularies = json.loads((T021 / 'category-vocabularies.json').read_text())
        self.lgb_expr = [pl.col(n).replace_strict({v: i for i, v in enumerate(vals)}, default=-1, return_dtype=pl.Int32)
                         for n, vals in vocabularies.items()]

    def score(self, raw, num_cols, timing):
        import rot83, land86
        from train import features as t021_features
        t = time.perf_counter()
        x87, z96 = row_features(raw, num_cols)
        vec87 = x87[:, 594:1042].reshape(len(raw), 14, 32)
        compact = np.column_stack([x87[:, :594], x87[:, 1105:], x87[:, 1042:1091]])
        tree021 = (t021_features(raw, True).select(self.lgb_cols).with_columns(self.lgb_expr)
                   .select(pl.all().cast(pl.Float32)).to_numpy())
        timing['features (trees)'] = timing.get('features (trees)', 0) + time.perf_counter() - t
        out = {}
        t = time.perf_counter()
        out['lightgbm'] = self.lgb.predict(tree021.astype(np.float64), num_threads=self.threads)
        timing['lightgbm'] = timing.get('lightgbm', 0) + time.perf_counter() - t
        views = {'t062_d12_r0': x87[:, :594], 't066_d6_r0': x87[:, :594], 't066_d12_r1': x87[:, :1105],
                 't066_d6_r1': x87[:, :1105], 't087_duration': x87, 't087_compact': compact, 't096_xgb_d6': z96}
        for arm in XGB_ARMS:
            t = time.perf_counter()
            if arm == 't087_paired':
                v = np.column_stack([compact, rot83.apply(vec87, self.rot)])
            elif arm in ('t087_learned', 't087_random'):
                v = np.column_stack([compact, land86.apply(vec87, self.land[arm.split('_')[1]])])
            else:
                v = views[arm]
            out[arm] = self.xgb[arm].inplace_predict(np.ascontiguousarray(v, dtype=np.float32))
            timing[arm] = timing.get(arm, 0) + time.perf_counter() - t
        return out


# ---------------------------------------------------------------- worker: neural models
class NeuralScorer:
    def __init__(self, threads, device='cpu'):
        import joblib, torch
        import t070
        import t094_worker as base94
        import t095_worker as base95
        from quantiles81 import transform as q_transform
        from feature_models import HeterogeneousClassifier
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = dev = device
        self.mlp = {}
        for kind in ('t087_gated', 't087_quantile'):
            ck = torch.load(S025 / f'{kind}.pt', map_location='cpu', weights_only=False)
            m = t070.Model(ck['width'], ck['kind']); m.load_state_dict(ck['state_dict']); m.to(dev).eval()
            self.mlp[kind] = m
        knots = joblib.load(S025 / 't087_quantile_knots.joblib')
        sc = np.load(S025 / 't087_gated_scaler.npz')
        loc, scale = sc['loc'], sc['scale']
        self.mlp_enc = {
            't087_quantile': lambda a: q_transform(np.asarray(a), knots),
            't087_gated': lambda a: np.nan_to_num(np.clip((np.asarray(a) - loc) / scale, -8.0, 8.0), nan=0.0).astype('f4'),
        }
        self.vocab = joblib.load(S025 / 't096_cat_vocab.joblib')['vocab']
        self.nets = {}
        for name in ('t096_q_tabm_s42', 't096_q_tabm_s43', 't096_dcnv2_r64_s42'):
            ck = torch.load(S025 / f'{name}.pt', map_location='cpu', weights_only=False)
            if 'dcnv2' in name:
                m = base94.DiverseNet(792, 14 * 34, ck['cards'], kind='dcnv2_r64')
            else:
                m = base95.QuantileTabM(792, 14 * 34, ck['cards'], width=256, members=32, dropout=0.2)
            m.load_state_dict(ck['state_dict']); m.to(dev).eval()
            self.nets[name] = m
        qk = joblib.load(S025 / 't096_q_tabm_knots.joblib')
        ds = np.load(S025 / 't096_dcnv2_r64_scaler.npz')
        med, sd = ds['med'], ds['sd']
        self.net_enc = {
            'q_tabm': lambda a: q_transform(np.asarray(a), qk),
            'dcnv2': lambda a: np.clip((np.where(np.isfinite(a), a, med) - med) / sd, -8.0, 8.0),
        }
        self.state = joblib.load(T021 / 'preprocessing.joblib')
        self.t021 = {}
        for name in ('tabm32', 'tabm8', 'dcn32'):
            ck = torch.load(T021 / name / 'model.pt', map_location='cpu', weights_only=True)
            m = HeterogeneousClassifier(**ck['model_config']); m.load_state_dict(ck['state_dict'], strict=True); m.to(dev).eval()
            self.t021[name] = m

    def score(self, raw, num_cols, timing):
        import t092_worker as base92
        from custom_network import transform_custom_features
        from tabm_experiment import predict as t021_predict
        from train import features as t021_features
        torch = self.torch
        t = time.perf_counter()
        x87, z96 = row_features(raw, num_cols)
        vecs = z96[:, 584:584 + 448].reshape(len(raw), 14, 32)
        norms = np.linalg.norm(vecs, axis=2)
        units = vecs / np.maximum(norms[:, :, None], 1e-6)
        xv = np.concatenate([units, np.log1p(norms)[:, :, None], (norms > 1e-6).astype('f4')[:, :, None]],
                            axis=2).reshape(len(raw), 14 * 34).astype('f4')
        xd = z96[:, KEEP_DENSE]
        cats = np.column_stack([
            np.zeros(len(raw), np.int64) if self.vocab[c] is None else
            raw[c].replace_strict(self.vocab[c], default=0, return_dtype=pl.Int64).to_numpy()
            for c in base92.LOW_CATS])
        x021, c021 = transform_custom_features(t021_features(raw, True), self.state)
        timing['features (neural)'] = timing.get('features (neural)', 0) + time.perf_counter() - t
        out = {}
        with torch.inference_mode():
            for name, m in self.t021.items():
                t = time.perf_counter()
                out[name] = t021_predict(m, x021, c021, self.device, 1024)
                timing[name] = timing.get(name, 0) + time.perf_counter() - t
            for kind, m in self.mlp.items():
                t = time.perf_counter()
                ps = [m(torch.from_numpy(self.mlp_enc[kind](x87[i:i + 2048])).to(self.device).half().float()).sigmoid().cpu().numpy()
                      for i in range(0, len(raw), 2048)]
                out[kind] = np.concatenate(ps)
                timing[kind] = timing.get(kind, 0) + time.perf_counter() - t
            for name, m in self.nets.items():
                t = time.perf_counter()
                enc = self.net_enc['dcnv2' if 'dcnv2' in name else 'q_tabm']
                ps = []
                for i in range(0, len(raw), 2048):
                    d = torch.from_numpy(np.asarray(enc(xd[i:i + 2048]), dtype='f4')).to(self.device).half().float()
                    v = torch.from_numpy(xv[i:i + 2048]).to(self.device).half().float()
                    o = m(d, v, torch.from_numpy(cats[i:i + 2048]).to(self.device)).sigmoid()
                    ps.append((o.mean(dim=1) if 'q_tabm' in name else o).cpu().numpy())
                out[name] = np.concatenate(ps)
                timing[name] = timing.get(name, 0) + time.perf_counter() - t
        return out


def run_worker(part, data, limit, batch, threads, dest, device='cpu'):
    import t092_worker as base92
    pf = pq.ParquetFile(data / 'test.parquet')
    assert pf.metadata.num_rows == TEST_ROWS
    num_cols = base92.numeric_cols(pl.scan_parquet(data / 'test.parquet').collect_schema())
    assert 'request_id' not in num_cols and len(num_cols) == 584
    ids = pl.read_csv(data / 'sample_submission.csv')['id'].to_numpy()
    t0 = time.perf_counter()
    scorer = (TreeScorer if part == 'trees' else NeuralScorer)(threads, device)
    names = TREE_MODELS if part == 'trees' else NEURAL_MODELS
    print(f'[{part}] loaded {len(names)} models in {time.perf_counter() - t0:.1f}s', flush=True)
    preds, timing, done, t0 = {k: [] for k in names}, {}, 0, time.perf_counter()
    for b in pf.iter_batches(batch_size=batch):
        raw = pl.from_arrow(b)
        if done + len(raw) > limit:
            raw = raw.slice(0, limit - done)
        np.testing.assert_array_equal(raw['id'].to_numpy(), ids[done:done + len(raw)])
        raw = raw.drop('request_id')  # never used by any model; dropped explicitly
        for k, v in scorer.score(raw, num_cols, timing).items():
            preds[k].append(np.asarray(v, dtype=np.float32))
        done += len(raw)
        rate = done / (time.perf_counter() - t0)
        if done < limit and (done // batch) % 8:
            continue
        print(f'[{part}] {done:>9,} / {limit:,} rows   {rate:,.0f} rows/s   ETA {(limit - done) / rate / 60:5.1f} min', flush=True)
        if done >= limit:
            break
    np.savez(dest, **{k: np.concatenate(v) for k, v in preds.items()},
             **{f'time:{k}': np.float64(v) for k, v in timing.items()})


# ---------------------------------------------------------------- driver
def load_reference():
    ref = {k: np.load(REFERENCE / f'{k}.npy') for k in ORDER if (REFERENCE / f'{k}.npy').exists()}
    comp = np.load(REFERENCE / 't021_components.npz')
    for k in T021_WEIGHTS:
        ref[k] = comp[k]
    assert set(ref) == set(ORDER), sorted(set(ORDER) - set(ref))
    return ref


def write_submission(ids, pred, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({'id': ids, 'watched': pred}).write_csv(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f'\nWrote {path} ({len(pred):,} rows, mean score {pred.mean():.6f})\nSHA-256 {digest}')


REMOTE_DATASET = 'dheerajgattupalli/sharechat-s025-demo'
REMOTE_KERNEL = 'dheerajgattupalli/sharechat-s025-live-demo'


def kaggle_cli(*args, capture=True):
    exe = Path(sys.executable).parent / ('kaggle.exe' if os.name == 'nt' else 'kaggle')
    cmd = [str(exe) if exe.exists() else 'kaggle', *map(str, args)]
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if r.returncode:
        raise RuntimeError(f"kaggle {' '.join(map(str, args))} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout if capture else ''


def upload_bundle():
    """One-off: upload models/, reference/ and src/ as a private Kaggle dataset used by the remote run."""
    import shutil, json as js
    stage = HERE / 'outputs' / 'remote-dataset'
    shutil.rmtree(stage, ignore_errors=True)
    for d in ('models', 'reference', 'src'):
        shutil.copytree(HERE / d, stage / d, ignore=shutil.ignore_patterns('__pycache__'))
    (stage / 'dataset-metadata.json').write_text(js.dumps({'title': 'sharechat-s025-demo', 'id': REMOTE_DATASET,
                                                           'licenses': [{'name': 'CC0-1.0'}]}))
    try:
        kaggle_cli('datasets', 'version', '-p', stage, '-m', 'S025 demo bundle', '--dir-mode', 'zip')
    except RuntimeError:
        kaggle_cli('datasets', 'create', '-p', stage, '--dir-mode', 'zip')
    print('Uploaded', REMOTE_DATASET)


def run_remote(args, rows):
    """Run the same pipeline on a Kaggle GPU, stream its log, and download submission.csv."""
    import json as js
    kdir = HERE / 'outputs' / 'remote-kernel'
    kdir.mkdir(parents=True, exist_ok=True)
    setup = (
        "import subprocess, sys, os, shutil\n"
        "from pathlib import Path\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'scikit-learn==1.6.1', 'tabm==0.0.3',\n"
        "                'rtdl_num_embeddings==0.0.12'], check=True)\n"
        "src = next(p.parent for p in Path('/kaggle/input').rglob('MANIFEST.json')).parent\n"
        "demo = Path('/kaggle/working/demo'); demo.mkdir(exist_ok=True)\n"
        "for d in ('models', 'reference', 'src'):\n"
        "    if not (demo / d).exists(): os.symlink(src / d, demo / d)\n"
        f"(demo / 'predict_s025.py').write_text({Path(__file__).read_text()!r})\n"
        "data = next(p.parent for p in Path('/kaggle/input').rglob('test.parquet') if (p.parent / 'sample_submission.csv').is_file())\n"
        f"subprocess.run([sys.executable, '-u', str(demo / 'predict_s025.py'), '--mode', 'local', '--device', 'cuda', '--rows', '{rows}',\n"
        "                '--data', str(data), '--out', '/kaggle/working/submission.csv'], check=True, cwd=demo)\n"
        "for p in (demo / 'outputs').glob('parts'): shutil.rmtree(p, ignore_errors=True)\n"
    )
    nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': setup.splitlines(True)}],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}, 'nbformat': 4, 'nbformat_minor': 4}
    (kdir / 'notebook.ipynb').write_text(js.dumps(nb))
    (kdir / 'kernel-metadata.json').write_text(js.dumps({
        'id': REMOTE_KERNEL, 'title': 'sharechat-s025-live-demo', 'code_file': 'notebook.ipynb', 'language': 'python',
        'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
        'dataset_sources': [REMOTE_DATASET], 'competition_sources': ['sharechat'], 'kernel_sources': [], 'model_sources': []}))
    t0 = time.time()
    print(f'Pushing {REMOTE_KERNEL} (Kaggle GPU, {rows} rows) ...', flush=True)
    print(kaggle_cli('kernels', 'push', '-p', kdir).strip().splitlines()[-1], flush=True)
    seen, status = 0, ''
    while True:
        time.sleep(20)
        status = kaggle_cli('kernels', 'status', REMOTE_KERNEL).strip().splitlines()[-1]
        try:
            lines = kaggle_cli('kernels', 'logs', REMOTE_KERNEL).splitlines()
        except RuntimeError:
            lines = []
        msgs = []
        for l in lines:
            if '"data":"' in l:
                try:
                    l = js.loads('{' + l[l.index('"data":"'):].rstrip(',]').rstrip('}') + '}')['data']
                except ValueError:
                    continue
            for m in l.splitlines():
                if m.strip() and (not msgs or msgs[-1] != m):
                    msgs.append(m)
        keep = [m for m in msgs if any(k in m for k in ('rows', 'loaded', 'Wrote', 'blend', 'SHA', 'Error', 'Traceback'))
                or m.startswith('  t')]
        for l in keep[seen:]:
            print('  [kaggle]', l, flush=True)
        seen = max(seen, len(keep))
        print(f'  {time.time() - t0:5.0f}s  {status.split()[-1]}', flush=True)
        if any(k in status for k in ('COMPLETE', 'ERROR', 'CANCEL')):
            break
    if 'COMPLETE' not in status:
        raise SystemExit(f'Remote run failed: {status}. Fallback: --mode local, or --blend-only.')
    out = HERE / 'outputs' / 'remote'
    out.mkdir(parents=True, exist_ok=True)
    kaggle_cli('kernels', 'output', REMOTE_KERNEL, '-p', out, '--file-pattern', r'^submission\.csv$')
    sub = next(out.rglob('submission.csv'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.replace(args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f'\nRemote run finished in {(time.time() - t0) / 60:.1f} min -> {args.out}\nSHA-256 {digest}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['remote', 'local'], default='remote',
                    help='remote (default): run on a Kaggle GPU and download the result; local: run on this CPU')
    ap.add_argument('--data', type=Path, default=HERE / 'data', help='folder with test.parquet and sample_submission.csv')
    ap.add_argument('--rows', default=None, help="test rows to score, or 'all' (default: all for remote, 50000 for local)")
    ap.add_argument('--batch', type=int, default=16384)
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--blend-only', action='store_true', help='skip inference; blend the saved per-model test scores')
    ap.add_argument('--submit', action='store_true', help='make a Kaggle late submission with the written file')
    ap.add_argument('--upload-bundle', action='store_true', help='one-off: upload models/reference/src for remote runs')
    ap.add_argument('--out', type=Path, default=HERE / 'outputs' / 'submission.csv')
    ap.add_argument('--worker', choices=['trees', 'neural'], help=argparse.SUPPRESS)
    ap.add_argument('--dest', type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    rows = args.rows or ('all' if args.mode == 'remote' else '50000')
    limit = TEST_ROWS if rows == 'all' else min(int(rows), TEST_ROWS)
    if args.worker:
        return run_worker(args.worker, args.data, limit, args.batch, args.threads, args.dest, args.device)
    if args.upload_bundle:
        return upload_bundle()
    if args.mode == 'remote' and not args.blend_only:
        run_remote(args, rows)
    else:
        score_local(args, limit)
    if args.submit:
        if not args.out.exists():
            raise SystemExit(f'No file to submit: {args.out}')
        print(kaggle_cli('competitions', 'submit', 'sharechat', '-f', args.out, '-m', 'S025 live reproduction (late)'))
        print('Submitted. Check the score with: kaggle competitions submissions sharechat')


def score_local(args, limit):
    sample = pl.read_csv(args.data / 'sample_submission.csv')
    ids = sample['id'].to_numpy()
    assert len(ids) == TEST_ROWS and sample['id'].n_unique() == TEST_ROWS
    np.testing.assert_array_equal(ids, np.load(REFERENCE / 'ids.npy'))
    ref = load_reference()

    if args.blend_only:
        write_submission(ids, final_blend(ref), args.out)
        return

    print(f'Scoring {limit:,} test rows with all 19 models on {args.device.upper()} ({args.threads} threads)')
    parts = HERE / 'outputs' / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    preds, timing = {}, {}
    # Tree and neural models run in separate processes, one after the other. Running them in parallel was slower
    # on Kaggle (4 CPU cores shared by feature building) and can deadlock on macOS (two OpenMP runtimes).
    cmd = lambda part: [sys.executable, __file__, '--mode', 'local', '--worker', part, '--dest', str(parts / f'{part}-{limit}.npz'),
                        '--data', str(args.data), '--rows', str(limit), '--batch', str(args.batch),
                        '--threads', str(args.threads), '--device', args.device]
    for part in ('trees', 'neural'):
        subprocess.run(cmd(part), check=True)
    for part in ('trees', 'neural'):
        with np.load(parts / f'{part}-{limit}.npz') as z:
            for k in z.files:
                (timing.__setitem__(k[5:], float(z[k])) if k.startswith('time:') else preds.__setitem__(k, z[k]))
    print(f'\nAll 19 models scored {limit:,} rows in {(time.perf_counter() - t0) / 60:.1f} min')

    print('\nPer-model check against the saved Kaggle test scores (same rows):')
    print(f'  {"model":<22}{"max |diff|":>12}{"corr":>14}{"seconds":>10}')
    for k in ORDER:
        r = ref[k][:limit]
        print(f'  {k:<22}{np.abs(preds[k] - r).max():>12.2e}{np.corrcoef(preds[k], r)[0, 1]:>14.10f}{timing.get(k, 0):>10.1f}')
    for k in ('features (trees)', 'features (neural)'):
        print(f'  {k:<48}{timing.get(k, 0):>10.1f}')
    pred = final_blend(preds)
    saved = final_blend({k: v[:limit] for k, v in ref.items()})
    print(f'\nFinal S025 blend vs saved: max |diff| {np.abs(pred - saved).max():.2e}, corr {np.corrcoef(pred, saved)[0, 1]:.10f}')

    if limit == TEST_ROWS:
        write_submission(ids, pred, args.out)
    else:
        print(f'Scored a {limit:,}-row slice; run with --rows all to write the full submission.')


if __name__ == '__main__':
    main()
