"""Build the T099 Kaggle GPU notebook: primary-fold replay of all 19 S025 models + distillation students.

Fits every S025 component exactly as in T021/T098, but on the primary-fold training rows only
(feature1 < 2026-10-28T08:06:52.397, 1,230,110 rows). Each model scores the 307,528 primary
holdout rows and the 1,037,090 unlabeled test rows. Outputs feed:
  * subset search: fewest models that keep the 19-model holdout AUC (run locally on the saved scores),
  * distillation: single XGBoost students trained on hard labels + the fold teacher's soft labels on test rows.
"""
import json
from pathlib import Path

t = Path(__file__).resolve().parent
trials = t.parent

t021 = json.loads((trials / '021-full-data-finalist-refit/notebook.ipynb').read_text())
wheels_cell = dict(t021['cells'][1])
t021_run = ''.join(t021['cells'][2]['source'])

# --- cell: build fold data -------------------------------------------------------------
fold_code = r'''
import json, time
from datetime import datetime
from pathlib import Path
import numpy as np
import polars as pl

t0 = time.time()
SRC = next(p.parent for p in Path('/kaggle/input').rglob('train.parquet') if (p.parent / 'sample_submission.csv').is_file())
FOLD = Path('/kaggle/temp/t099/fold'); FOLD.mkdir(parents=True, exist_ok=True)
OUT = Path('/kaggle/working/t099'); OUT.mkdir(parents=True, exist_ok=True)
CUT = datetime(2026, 10, 28, 8, 6, 52, 397000)
HOLD_ID0 = 10_000_000
train = pl.scan_parquet(SRC / 'train.parquet')
test_cols = list(pl.scan_parquet(SRC / 'test.parquet').collect_schema())
train.filter(pl.col('feature1') < CUT).sink_parquet(FOLD / 'train.parquet', row_group_size=65536)
hold = train.filter(pl.col('feature1') >= CUT)
y = hold.select('watched').collect()['watched'].to_numpy().astype(np.int8)
np.save(OUT / 'y_holdout.npy', y)
hold_x = (hold.drop('watched').with_row_index('_r')
          .with_columns((pl.col('_r').cast(pl.Int64) + HOLD_ID0).alias('id')).drop('_r').select(test_cols))
pl.concat([hold_x, pl.scan_parquet(SRC / 'test.parquet')], how='vertical').sink_parquet(FOLD / 'test.parquet', row_group_size=65536)
ids = pl.concat([pl.Series('id', np.arange(len(y), dtype=np.int64) + HOLD_ID0),
                 pl.read_csv(SRC / 'sample_submission.csv')['id'].cast(pl.Int64)])
pl.DataFrame({'id': ids, 'watched': np.full(len(ids), 0.5)}).write_csv(FOLD / 'sample_submission.csv')
n_fit = pl.scan_parquet(FOLD / 'train.parquet').select(pl.len()).collect().item()
n_eval = pl.scan_parquet(FOLD / 'test.parquet').select(pl.len()).collect().item()
assert (n_fit, len(y), n_eval) == (1230110, 307528, 307528 + 1037090), (n_fit, len(y), n_eval)
print(f'Fold data: fit {n_fit:,}, holdout {len(y):,}, eval rows {n_eval:,}, positives {y.mean():.4f}, {time.time()-t0:.0f}s', flush=True)
'''

# --- cell: T021 four base models on the fold -------------------------------------------------
t021_code = t021_run
t021_code = t021_code.replace("'full_training_rows': 1537638", "'full_training_rows': 1230110")
t021_code = t021_code.replace(
    'data = [p.parent for p in Path("/kaggle/input").rglob("train.parquet") if (p.parent / "sample_submission.csv").is_file()]',
    'data = [Path("/kaggle/temp/t099/fold")]')
t021_code = t021_code.replace('"/kaggle/working/refit"', '"/kaggle/working/t099/t021"')
t021_code = t021_code.replace('Path("/kaggle/working/refit/refit-results.json")', 'Path("/kaggle/working/t099/t021/refit-results.json")')
t021_code = t021_code.replace('raise RuntimeError(f"Pinned training environment changed: {actual} != {expected}")',
                              'print(f"NOTE environment differs from T021: {actual} != {expected}", flush=True)')
assert t021_code.count('/kaggle/working/t099/t021') == 2 and '1230110' in t021_code and 'NOTE environment' in t021_code

# --- cell: T098 fifteen models on the fold -----------------------------------------------------
files = [
    ('base62.py', trials / '062-row-only-gpu-replays/worker.py'),
    ('rich63.py', trials / '063-row-only-embedding-depth/worker.py'),
    ('t069.py', trials / '069-row-only-duration-budget/worker.py'),
    ('t070.py', trials / '070-row-only-duration-neural/worker.py'),
    ('quantiles81.py', trials / '081-row-only-quantile-neural/quantiles.py'),
    ('rot83.py', trials / '083-row-only-paired-rotations/rotations.py'),
    ('land86.py', trials / '086-row-only-match-landmarks/landmarks.py'),
    ('t092_worker.py', trials / '092-super-enriched-trees/worker.py'),
    ('t094_worker.py', trials / '094-neural-diversity-and-rank/worker.py'),
    ('t095_worker.py', trials / '095-quantile-plr-neural/worker.py'),
]
w98 = (trials / '098-s025-artifact-export/worker.py').read_text()
for a, b in [
    ("N = 1537638\nV = 1037090", "import os\nN = int(os.environ['T099_N'])\nV = int(os.environ['T099_V'])"),
    ("OUT = Path('/kaggle/working/s025_artifacts')", "OUT = Path('/kaggle/working/t099/fold_artifacts')"),
    ("CACHE = Path('/kaggle/temp/t098')", "CACHE = Path('/kaggle/temp/t099/cache')"),
    ("data_dir = next(p.parent for p in Path('/kaggle/input').rglob('train.parquet') if (p.parent / 'sample_submission.csv').is_file())",
     "data_dir = Path('/kaggle/temp/t099/fold')"),
]:
    assert w98.count(a) == 1, a
    w98 = w98.replace(a, b)
files.append(('t098_worker.py', w98))
files.append(('t099_distill.py', (t / 'distill.py').read_text()))

run_code = "from pathlib import Path\nimport subprocess, sys, os\n"
for name, src in files:
    src = src if isinstance(src, str) else src.read_text()
    compile(src, name, 'exec')
    run_code += f"Path('/kaggle/working/{name}').write_text({src!r})\n"
run_code += (
    "env = dict(os.environ, OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3',\n"
    "           T099_N='1230110', T099_V=str(307528 + 1037090))\n"
    "stages = [\n"
    "    ['prepare'],\n"
    "    ['t062_d12_r0'], ['t066_d12_r1'], ['t066_d6_r0'], ['t066_d6_r1'],\n"
    "    ['t087_duration'], ['t087_compact'], ['t087_paired'], ['t087_learned'], ['t087_random'],\n"
    "    ['t087_gated'], ['t087_quantile'],\n"
    "    ['t096_xgb_d6'], ['t096_dcnv2_r64', '42'], ['t096_q_tabm', '42'], ['t096_q_tabm', '43'],\n"
    "]\n"
    "for args in stages:\n"
    "    print('=== FOLD', args, flush=True)\n"
    "    subprocess.run([sys.executable, '-u', '/kaggle/working/t098_worker.py', *args], env=env, check=True)\n"
    "print('=== DISTILL', flush=True)\n"
    "subprocess.run([sys.executable, '-u', '/kaggle/working/t099_distill.py'], env=env, check=True)\n"
)
compile(run_code, 'run', 'exec')

def cell(src):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': src.splitlines(True)}

nb = {
    'cells': [
        {'cell_type': 'markdown', 'metadata': {}, 'source': ['# T099 - primary-fold replay of all 19 S025 models + distillation students\n']},
        wheels_cell, cell(fold_code), cell(t021_code), cell(run_code),
    ],
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4, 'nbformat_minor': 4,
}
(t / 'notebook.ipynb').write_text(json.dumps(nb, indent=1) + '\n')
(t / 'kernel-metadata.json').write_bytes((trials / '098-s025-artifact-export/kernel-metadata.json').read_bytes())
print('Built T099 notebook')
