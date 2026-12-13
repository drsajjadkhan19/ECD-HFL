#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; DATA="${ECDHFL_DATA:-$ROOT/data/processed}"
cd $ROOT
read -r region method seed tag rest <<< "$1"
[ "$tag" = "-" ] && tag=""
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m ecdhfl.run --data $DATA/${region}_2023_m01-12.npz \
  --config $ROOT/campaign/configs/main.json --method $method --seed $seed --out $ROOT/campaign/runs/$region \
  ${tag:+--tag $tag} ${rest:+--set $rest} > $ROOT/campaign/${LOGDIR:-logs}/${region}_${method}_${tag}_s${seed}.log 2>&1
rc=$?
echo "$(date +%T) done [$1] exit $rc" >> $ROOT/campaign/progress.txt
