"""Build the T101 Kaggle notebook (soft weights + student ensemble)."""
import json
from pathlib import Path

t = Path(__file__).resolve().parent
trials = t.parent
wheels = dict(json.loads((trials / '021-full-data-finalist-refit/notebook.ipynb').read_text())['cells'][1])
files = [
    ('base62.py', trials / '062-row-only-gpu-replays/worker.py'),
    ('quantiles81.py', trials / '081-row-only-quantile-neural/quantiles.py'),
    ('rot83.py', trials / '083-row-only-paired-rotations/rotations.py'),
    ('land86.py', trials / '086-row-only-match-landmarks/landmarks.py'),
    ('t092_worker.py', trials / '092-super-enriched-trees/worker.py'),
    ('t094_worker.py', trials / '094-neural-diversity-and-rank/worker.py'),
    ('t095_worker.py', trials / '095-quantile-plr-neural/worker.py'),
    ('t100_worker.py', trials / '100-better-distillation/worker.py'),
    ('t101_worker.py', t / 'worker.py'),
]
code = "from pathlib import Path\nimport subprocess, sys, os\n"
for name, path in files:
    src = path.read_text(); compile(src, name, 'exec')
    code += f"Path('/kaggle/working/{name}').write_text({src!r})\n"
code += ("env = dict(os.environ, OMP_NUM_THREADS='4')\n"
         "subprocess.run([sys.executable, '-u', '/kaggle/working/t101_worker.py'], env=env, check=True)\n")
cell = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(True)}
nb = {'cells': [wheels, cell(code)], 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
      'nbformat': 4, 'nbformat_minor': 4}
(t / 'notebook.ipynb').write_text(json.dumps(nb, indent=1) + '\n')
(t / 'kernel-metadata.json').write_text(json.dumps({
    'id': 'dheerajgattupalli/sharechat-distill-gpu', 'title': 'ShareChat Distill GPU', 'code_file': 'notebook.ipynb',
    'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_internet': False,
    'dataset_sources': ['dheerajgattupalli/sharechat-s025-teacher'], 'competition_sources': ['sharechat'],
    'kernel_sources': ['dheerajgattupalli/sharechat-model-experiments-gpu'], 'model_sources': []}) + '\n')
print('Built T101')
