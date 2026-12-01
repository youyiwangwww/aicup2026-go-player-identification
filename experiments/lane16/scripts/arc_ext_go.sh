#!/usr/bin/env bash
cd "/mnt/c/Users/<local-user>/比賽/ai cup/aicup-go-2026"
export R1EXP="/mnt/c/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/" OMP_NUM_THREADS=2
S=exp/t1/r1_methods_20261124/lane16/scripts/arc_ext.py; O=exp/t1/r1_methods_20261124/lane16/scores
TAG=fp2 FP2=0.7 .venv/bin/python -B $S $O 0,1,2 v2_e0 v2_e1 v2_e2 v2_e3 v2_e4 pub2 priv2
echo EXIT=$?
