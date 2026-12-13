# ECD-HFL: Hierarchical Federated Learning with an Exogenous Context Downlink

Code for the article "Hierarchical Federated Learning with an Exogenous Context Downlink for Traffic Forecasting in 6G-Enabled Intelligent Internet of Things Systems" by Sajjad Ahmad Khan et al., submitted to Computer Modeling in Engineering & Sciences (CMES).

ECD-HFL is a three-tier hierarchical federated learning scheme (sensors, 6G access points, fog servers, cloud). Each fog encodes incident and weather records that the sensors never see into a small context vector, the access point multicasts the context to its sensors, the sensors condition a shared GRU forecaster on it through feature-wise linear modulation (FiLM), and the fog trains its private encoder from securely summed context gradients. The fog may also fine-tune the shared model on edge-mean data under a compute cap.

The suite has two parts.

- The Python code (`ecdhfl/`, `data_prep/`, `campaign/`, `analysis/`, `figures/`, `tests/`) prepares the data, trains every method, runs the statistics and computes the payload and latency model. It is pure NumPy, with SciPy for the statistics. The GRU backbone, FiLM head and fog encoder use hand-written gradients that the unit tests check against finite differences.
- `matlab/` holds the MATLAB R2026b script that draws every result figure of the article from the logged results, recomputes the payload and latency model of Proposition 1 and checks both against the Python output.

## Repository layout

| Path | Content |
|---|---|
| `ecdhfl/` | Model (GRU, FiLM head, encoder), data layer, ECD-HFL training loop and baselines, payload and latency model, statistics, command-line runner |
| `tests/` | 18 unit tests (`python -m pytest -q tests`) |
| `data_prep/` | Extraction of the regional sensors from the XTraffic monthly files and the build of the processed regional files, with the NOAA station list |
| `campaign/` | Configuration, job lists, worker and driver scripts, learning-rate selection and the result summarizer |
| `analysis/latency.py` | Payload and round latency (Proposition 1) for the 6G and 5G link settings |
| `analysis/seed_tests.py` | Seed-level paired t-tests quoted in the article |
| `figures/` | Figure data export, Python versions of the figures and the LaTeX results table |
| `matlab/ecdhfl_cmes_figures.m` | MATLAB R2026b figures (one vector PDF and EPS per panel) and model checks |
| `matlab/data/` | Inputs of the MATLAB script (copies of `results/all_runs.csv`, `results/curves.csv`, `results/latency_payload.csv`) |
| `results/` | Summary results of the finished campaign, from which every table and figure can be regenerated without retraining |
| `experiments/` | Synthetic sanity check and design diagnostics |

## Where each result of the article comes from

| Article item | Produced by | Input |
|---|---|---|
| Table 3 (test errors) | `campaign/summarize.py`, `figures/make_table.py` | `results/all_runs.csv` |
| Per-sensor Wilcoxon tests (Holm) | `campaign/summarize.py` | run files, output in `results/tests.csv` |
| Seed-level paired t-tests | `analysis/seed_tests.py` | `results/all_runs.csv` |
| Figures 2 and 3 | `matlab/ecdhfl_cmes_figures.m` | `matlab/data/all_runs.csv`, `matlab/data/curves.csv` |
| Figure 4a | `matlab/ecdhfl_cmes_figures.m` | `matlab/data/all_runs.csv` |
| Figure 4b and latency values | `analysis/latency.py`, checked by the MATLAB script | link parameters in the scripts |
| Figure 4c and payload values | MATLAB script, checked against the logged bits | `matlab/data/all_runs.csv` |
| Encoder learning-rate selection | `campaign/select_eta_phi.py` | `results/eta_phi_selection.json` |

## Requirements

Python 3.10 or later with the packages in `requirements.txt` (NumPy, SciPy, pandas, matplotlib, pytest). MATLAB R2026b for the figures (base MATLAB only, no toolboxes; `exportgraphics`, `yline` and `groupsummary` are used). A full training run on one region of about 1,000 sensors takes about 10 min on one CPU core and about 2.6 GB of memory.

## Quick start without retraining

```
python -m pytest -q tests
python analysis/latency.py
python analysis/seed_tests.py
```
Then open MATLAB in `matlab/` and run

```
>> ecdhfl_cmes_figures
```
The script writes `matlab/pdf/*.pdf`, `matlab/eps/*.eps` and `matlab/matlab_check.txt`, which lists the test metrics per method and the differences between the MATLAB and Python payload and latency values.

## Full reproduction from the public data

See `DATA.md` for the data sources and licences. Then

```
export ECDHFL_DATA=$PWD/data/processed
bash campaign/run_campaign2.sh       # learning-rate selection, main runs, Los Angeles runs
python campaign/summarize.py         # tables, curves, per-sensor tests
python analysis/latency.py           # payload and latency
python figures/make_figure_data.py   # CSV exports
```
Each run trains one method with one seed and writes one JSON file, so an interrupted campaign resumes where it stopped.

## Citation

See `CITATION.cff`. Please cite the article once it is published.

## License

Code: MIT (see `LICENSE`). Data: see `DATA.md` for the licences of the sources, which are not redistributed here.
