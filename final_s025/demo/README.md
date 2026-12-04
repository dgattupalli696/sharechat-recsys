# S025 live demo: reproduce the submission on CPU

`predict_s025.py` loads the 19 trained models, rebuilds every feature from each test row alone, scores the test set on CPU and applies the fixed S025 blend. It needs no GPU, no internet and no `request_id`.

Tree models (XGBoost, LightGBM) and neural models (PyTorch) run in two separate worker processes, because their OpenMP runtimes can deadlock in one process.

## Folder layout

```
final_s025/demo/
  predict_s025.py      entry point
  pyproject.toml       pinned environment (uv)
  uv.lock
  src/                 frozen feature/model code used on Kaggle
  models/              19 trained models + frozen preprocessors (GitHub release s025-final)
  reference/           each model's saved Kaggle test scores, for the match check
  data/                test.parquet + sample_submission.csv (Kaggle)
  outputs/             submission.csv and logs are written here
```

`models/`, `reference/` and `data/` are not in git. They come from the GitHub release, from Kaggle, or from the USB backup.

## Windows setup (HP OmniBook, Ryzen AI 5, 16 GB)

In PowerShell:

```powershell
# 1. Tools (once)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
winget install --id Git.Git -e

# 2. Code
git clone https://github.com/dgattupalli696/sharechat-recsys.git
cd sharechat-recsys\final_s025\demo

# 3. Models, reference scores and data: copy from the USB backup
#    (or download s025-demo-bundle.zip from the GitHub release and unzip here)
#    You should end up with .\models, .\reference and .\data next to predict_s025.py

# 4. Environment (installs Python 3.12 and the pinned CPU-only packages)
uv sync

# 5. Check: 16k rows with all 19 models, about 1 minute
uv run python predict_s025.py --rows 16384
```

To refresh the data from Kaggle instead of the USB copy, run:
`kaggle competitions download sharechat -p data` and unzip it in `data`.

## Running it

`predict_s025.py` has two modes:

| Mode | Command | Where it runs | Full test set |
|---|---|---|---|
| **remote** (default) | `uv run python predict_s025.py` | Kaggle GPU kernel `sharechat-s025-live-demo`; streams its log, downloads `outputs/submission.csv` | ~14.5 min + any Kaggle queue |
| local | `uv run python predict_s025.py --mode local --rows all` | this machine's CPU | ~22 min on an M1 |

Other options:

- `--mode local --rows 50000`: all 19 models on 50k rows, about 1 minute, with a per-model match check against the saved Kaggle scores.
- `--blend-only`: rebuilds the submission in seconds from the saved per-model scores (fallback).
- `--submit`: makes a Kaggle late submission with the written file.
- `--upload-bundle`: one-off upload of `models/`, `reference/` and `src/` as the private dataset `sharechat-s025-demo` used by remote mode. This is already done.

Remote mode needs a Kaggle API token (`~/.kaggle/kaggle.json`, on Windows `C:\Users\<you>\.kaggle\kaggle.json`). Local mode needs `data/`.

## Suggested live flow (15 minutes)

1. When the talk starts, run `uv run python predict_s025.py` in a second terminal. It finishes in the background unless Kaggle queues it.
2. Live: `uv run python predict_s025.py --mode local --rows 50000`. All 19 models score 50k rows on the laptop and match the Kaggle scores (~1 min).
3. Show the finished remote log and `outputs/submission.csv`, then `kaggle competitions submit sharechat -f outputs/submission.csv -m "live"`. Expected private score: 0.83747.
4. If Kaggle is queued or the network is down, run `--blend-only` (seconds), or show the late submission already made (0.83747).

## Expected results

- Late submission of the CPU-reproduced file: **0.83747 private / 0.83562 public**, identical to the original S025.
- The models in `models/` were refit in the export run (T098) with the same code and settings as S025. GPU training isn't bit-for-bit deterministic, so the reproduced file can differ from the original submission in the 4th–5th decimal of AUC.
