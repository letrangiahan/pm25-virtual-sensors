#!/bin/bash
# Bogota, London, Hong Kong, Oslo, Portland: every run of the paper, one job at a time. Needs $AIR_DATA/extra/<Net>/ (build_new_networks.py).
set -e
CODE="$(cd "$(dirname "$0")" && pwd)"
cd "${AIR_DATA:?set AIR_DATA to the data folder}"
mkdir -p new_parts new_main new_group results_splearn3
for n in Bogota London HongKong Oslo Portland; do
  cap=80000; [ $n = London ] && cap=40000
  python3 "$CODE"/run_new.py extra/$n "$CODE" new_parts $cap      # strict leave-one-station-out, mean, median, nearest, IDW
  python3 "$CODE"/kriging_new.py extra/$n "$CODE" new_parts
  python3 "$CODE"/group_out.py $n new_group 10
  python3 "$CODE"/spatial_learned.py $n results_splearn3
done
python3 "$CODE"/../3_analysis/merge_new.py new_parts new_main
