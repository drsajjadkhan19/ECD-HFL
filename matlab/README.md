# MATLAB figures and model checks

`ecdhfl_cmes_figures.m` (MATLAB R2026b, base MATLAB) reads `data/all_runs.csv`, `data/curves.csv` and `data/latency_payload.csv`, recomputes the per-method test metrics, the payload of a run and the round latency of Proposition 1 for the Orange County hierarchy, and writes one vector PDF and one EPS file per figure panel to `pdf/` and `eps/`, without titles and with the legends inside the axes. The file `matlab_check.txt` lists the metrics and the largest difference between the MATLAB and Python latency values and between the modelled and logged payloads.

Run from this folder:

```
>> ecdhfl_cmes_figures
```

Panel files: `fig2a/b/c_convergence_*` (validation MAE per cloud round), `fig3a/b/c_relative_*` (test MAE change against HFL by horizon), `fig4a_context_size`, `fig4b_round_latency`, `fig4c_payload`.
