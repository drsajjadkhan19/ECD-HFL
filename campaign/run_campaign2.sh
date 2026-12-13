#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; DATA="${ECDHFL_DATA:-$ROOT/data/processed}"
cd $ROOT/campaign
while [ "$(pgrep -fc 'ecdhfl.run')" -gt 0 ]; do sleep 10; done
mkdir -p runs_tune/orange
printf "orange ecd_noft 0 phi1 eta_phi=1.0\norange ecd_noft 0 phi5 eta_phi=5.0\n" > jobs_phi.txt
sed 's#--out $ROOT/campaign/runs/$region#--out $ROOT/campaign/${OUTDIR:-runs}/$region#' worker.sh > worker_tune.sh; chmod +x worker_tune.sh
OUTDIR=runs_tune LOGDIR=logs_tune xargs -P 2 -I{} ./worker_tune.sh "{}" < jobs_phi.txt
python3 select_eta_phi.py >> progress.txt 2>&1
echo "$(date +%T) eta_phi selected" >> progress.txt
LOGDIR=logs xargs -P 2 -I{} ./worker.sh "{}" < jobs_main.txt
echo "$(date +%T) BATCH main finished" >> progress.txt
LOGDIR=logs xargs -P 1 -I{} ./worker.sh "{}" < jobs_la.txt
echo "$(date +%T) BATCH la finished" >> progress.txt
