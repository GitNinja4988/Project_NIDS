# Project_NIDS: How Much Does NIDS Evaluation Overestimate Performance?

EAS 510 (Basics of AI), Fall 2026, Project 2. **Arya Pravin Joshi and Aditya More**, University at Buffalo.

Flow-based machine-learning intrusion detectors often score above 99% on CIC-IDS2017 under a random
train/test split. This project measures how much of that performance survives stricter evaluation on
CIC-IDS2017 and UNSW-NB15: a later day (train Monday–Wednesday, test Friday), the official UNSW-NB15
partition, leave-one-attack-family-out (LOFO) and a cross-dataset test. Five detectors are compared:
logistic regression (baseline), random forest, HistGradientBoosting, a benign-only Isolation Forest and a
hybrid that falls back on the anomaly score. The main metric is recall at 1% false positive rate (FPR), with
the alert threshold chosen on validation data. Extra experiments: a port-feature ablation, a check on the
corrected CIC-IDS2017 release, an error analysis of missed port scans and botnets, and validation-only
tuning.

Report: [report.md](report.md)

## Results summary

Full data, recall at 1% FPR, mean of seeds 0–2 (higher is better). LOFO rows give recall on the held-out
family, averaged over families. Source: [results/full/analysis/main_table.csv](results/full/analysis/main_table.csv).

| Dataset / protocol | LogReg | Random forest | HistGB | Isolation Forest | Hybrid |
|---|---:|---:|---:|---:|---:|
| CIC random | 0.894 | 1.000 | 1.000 | 0.019 | 1.000 |
| CIC time (test = Friday) | 0.373 | 0.382 | 0.381 | 0.042 | 0.381 |
| CIC LOFO (held-out family) | 0.097 | 0.442 | 0.407 | 0.007 | 0.407 |
| UNSW random | 0.492 | 0.757 | 0.754 | 0.035 | 0.754 |
| UNSW official split | 0.558 | 0.777 | 0.807 | 0.068 | 0.807 |
| UNSW LOFO (held-out family) | 0.301 | 0.563 | 0.675 | 0.035 | 0.675 |
| Cross: train CIC, test UNSW | 0.000 | 0.063 | 0.019 | 0.056 | 0.019 |
| Cross: train UNSW, test CIC | 0.174 | 0.002 | 0.443 | 0.521 | 0.443 |
| Corrected CIC random | 0.989 | 1.000 | 1.000 | 0.007 | 1.000 |
| Corrected CIC time | 0.375 | 0.625 | 0.375 | 0.058 | 0.178 |

- On CIC-IDS2017, recall falls from about 1.00 (random split) to about 0.38 when testing on Friday.
- Port scans and botnets are almost never detected once they are unseen (LOFO recall 0.016 and 0.001 for
  HistGradientBoosting).
- Isolation Forest stays below 0.07 recall at 1% FPR, and the hybrid reduces to HistGradientBoosting.
- Keeping port columns raises Friday recall to about 0.55, mostly through a DDoS port shortcut.
- The corrected CIC-IDS2017 release gives a similar time-split gap; cross-dataset transfer fails.

## Repository layout

```
README.md                 overview and run instructions
report.md                 final report
main.py                   single entry point
requirements.txt          pinned dependencies
config.py                 paths, seeds, splits and hyperparameters
src/
  data_io.py              loads the sample or the cleaned full data
  splits.py               random, time, official, LOFO and cross-dataset splits; leakage checks
  models.py               logistic regression, random forest, HistGradientBoosting, Isolation Forest, hybrid
  metrics.py              threshold at 1% FPR, recall, AUROC, AUPRC, per-family recall
  evaluate.py             fit, score, check and save one run
  analysis.py             analysis tables and figures from the saved runs
  tune.py                 validation-only grid search
data/
  download.py             downloads the full datasets and checks MD5
  clean.py                cleaning into data/processed/*.parquet
  make_sample.py          builds the bundled sample
  sample/                 bundled sample (CIC-IDS2017 40,000 flows, UNSW-NB15 10,000 flows)
results/
  sample/                 outputs of python main.py
  full/                   outputs of python main.py --full (used in the report)
tests/smoke_test.py       synthetic-data check of the whole pipeline
dashboard/                optional local dashboard (python dashboard/server.py)
```

## Environment

- Tested with Python 3.13.5 on Debian GNU/Linux 13 (x86-64, 8 CPU cores, 15 GB RAM) and on macOS (Apple
  silicon), CPU only.
- Pinned packages in [requirements.txt](requirements.txt): numpy, pandas, scikit-learn, scipy, joblib,
  threadpoolctl, pyarrow, requests, matplotlib. scikit-learn 1.9.1 needs Python 3.11 or newer.
- No system packages, GPU, credentials, network access or paid services are needed for the sample run.

## Run the sample

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

`python main.py` runs the whole workflow on the bundled sample in `data/sample/` with seed 0: loading,
splitting with leakage checks, fitting, threshold selection on validation and evaluation for all five models on
the random, CIC time, UNSW official, LOFO (6 CIC and 9 UNSW families) and cross-dataset protocols, then the
CIC port ablation, then the analysis tables and figures. It prints one metrics line per run, the gap table and
the main table. It makes 115 runs and took about 3 minutes (181 s) on the Linux machine above, with peak memory under 1 GB. Outputs:

- [results/sample/summary.csv](results/sample/summary.csv), [results/sample/gap_table.csv](results/sample/gap_table.csv),
  [results/sample/per_family_recall.csv](results/sample/per_family_recall.csv): main job
- `results/sample/*__keep_ports.*`: port ablation
- `results/sample/runs/*.json`: one file per run, with metrics, leakage report, split sizes and parameters
- `results/sample/analysis/*.csv` and `results/sample/figures/*.png`: tables and figures
- `results/sample/runtime*.json`: configuration and run time of each job

Other commands:

```bash
python main.py --seeds 0 1 2
python tests/smoke_test.py
python -m src.tune --dataset cic --scope sample
python -m src.analysis --scope sample
```

The smoke test ends with `SYNTHETIC smoke test passed`.

### Expected sample output

Seed 0, from [results/sample/analysis/main_table.csv](results/sample/analysis/main_table.csv) (recall at 1% FPR;
for LOFO, mean recall on the held-out family):

| Dataset / protocol | LogReg | Random forest | HistGB | Isolation Forest | Hybrid |
|---|---:|---:|---:|---:|---:|
| CIC random | 0.667 | 0.994 | 0.999 | 0.031 | 0.999 |
| CIC time (test = Friday) | 0.227 | 0.247 | 0.229 | 0.022 | 0.229 |
| CIC LOFO (held-out family) | 0.046 | 0.114 | 0.272 | 0.013 | 0.272 |
| UNSW random | 0.563 | 0.747 | 0.735 | 0.065 | 0.735 |
| UNSW official split | 0.562 | 0.748 | 0.719 | 0.021 | 0.719 |
| UNSW LOFO (held-out family) | 0.401 | 0.505 | 0.620 | 0.069 | 0.623 |
| Cross: train CIC, test UNSW | 0.000 | 0.029 | 0.023 | 0.045 | 0.026 |
| Cross: train UNSW, test CIC | 0.269 | 0.000 | 0.183 | 0.501 | 0.183 |

Sample numbers differ from full-data numbers because rare attacks are kept in full in the sample. With the
pinned versions and single-threaded BLAS the runs are deterministic on one machine; across operating systems
and CPUs, differences of up to about 0.01 in recall are expected from floating-point differences in tree
building and thresholding on small validation sets.

## Full experiment

```bash
python data/download.py
python data/download.py --cic-improved
python data/clean.py
python data/clean.py --cic-improved
python main.py --full
python -m src.analysis --scope full --diagnostic
python -m src.tune --dataset unsw --scope full
```

- `data/download.py` fetches CIC-IDS2017 MachineLearningCSV (the official link needs registration, so a
  public mirror with the same MD5 is used), the UNSW-NB15 official training and testing CSVs, and with
  `--cic-improved` the corrected CIC-IDS2017 release of Engelen et al. MD5 checksums are printed for every file.
  Data were retrieved in November 2026.
- `data/clean.py` writes `data/processed/*_clean.parquet` and a row-count log. Cleaning CIC-IDS2017 needs about
  9 GB of RAM and takes about one minute.
- `python main.py --full` runs the main job (both datasets, five protocols, five models, seeds 0–2), the port
  ablation and the corrected CIC-IDS2017 job, 375 runs in total, and writes them to `results/full/`. Each run is
  saved when it finishes; `--resume` skips saved runs. The largest CIC runs take several minutes each, and the
  whole plan takes several hours on 8 CPU cores with about 10 GB of RAM. Single jobs can be run with, for
  example, `python main.py --full --datasets cic --splits lofo`.
- The full results in `results/full/` were produced with the pinned versions in `requirements.txt`; repeating a
  run reproduces its metrics exactly on the same machine.

## Data and permissions

- CIC-IDS2017: Canadian Institute for Cybersecurity, Sharafaldin et al., ICISSP 2018.
- UNSW-NB15: Moustafa and Slay, MilCIS 2015.
- Corrected CIC-IDS2017: Engelen et al., IEEE SPW 2021, and Liu et al., IEEE CNS 2022.

All three are public research datasets that must be cited when used. The repository contains only the small
sample in `data/sample/`; see [data/sample/SAMPLE_README.md](data/sample/SAMPLE_README.md) for how it was drawn
and how it differs from the full data. Raw and processed data are excluded by `.gitignore`.
