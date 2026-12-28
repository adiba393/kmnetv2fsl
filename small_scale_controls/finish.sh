#!/bin/bash
# After the training: analyses without training, tables and figures. Can also be run on an incomplete set of runs.
set -e
cd "$(dirname "$0")"; P=env/bin/python; export TF_CPP_MIN_LOG_LEVEL=3
$P 3_small_study.py extras --data data --out out > /dev/null      # patches of the training slides; inputs and functions of the KAN layers
$P 4_membership.py --data data --out out > out/extras/membership.txt
$P 5_analyse.py | tee out/summary.txt                              # all numbers: analysis/stats6.json; readable: out/summary.txt
$P 6_tables.py > analysis/tables.tex                               # Supplementary Tables S5 and S6
$P 7_figures.py                                                    # Fig. 4, Supplementary Figs. S1 and S2, in analysis/
