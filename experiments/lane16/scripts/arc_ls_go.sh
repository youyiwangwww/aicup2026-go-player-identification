#!/usr/bin/env bash
cd "/mnt/c/Users/<local-user>/比賽/ai cup/aicup-go-2026"
export R1EXP="/mnt/c/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/" OMP_NUM_THREADS=2
S=exp/t1/r1_methods_20261124/lane16/scripts/arc_ls.py; O=exp/t1/r1_methods_20261124/lane16/scores
P="v2_e0 v2_e1 v2_e2 v2_e3 v2_e4 pub2 priv2"
TAG=ce MARG=0 FP2=0.7 HID=2048 DROP=0.5 EP=60 .venv/bin/python -B $S $O 0,1,2 $P
TAG=ls FP2=0.7 HID=2048 DROP=0.5 EP=60 LS=0.1 .venv/bin/python -B $S $O 0,1,2 $P
echo EXIT=$?
