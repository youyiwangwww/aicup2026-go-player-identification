#!/usr/bin/env bash
cd "/mnt/c/Users/<local-user>/比賽/ai cup/aicup-go-2026"
export R1EXP="/mnt/c/Users/<local-user>/比賽/ai cup/aicup-go-2026/exp/t1/" OMP_NUM_THREADS=2
S=exp/t1/r1_methods_20261124/lane16/scripts/arc_grid.py; O=exp/t1/r1_methods_20261124/lane16/scores
P="v2_e0 v2_e1 v2_e2 v2_e3 v2_e4 pub2 priv2"
TAG=s5 .venv/bin/python -B $S $O 0,1,2,3,4 $P
TAG=fp2 FP2=0.7 .venv/bin/python -B $S $O 0,1,2,3,4 $P
TAG=big HID=2048 DROP=0.5 EP=60 .venv/bin/python -B $S $O 0,1,2,3,4 $P
TAG=m35 MARG=0.35 .venv/bin/python -B $S $O 0,1,2,3,4 $P
TAG=d512 OUTD=512 .venv/bin/python -B $S $O 0,1,2,3,4 $P
echo EXIT=$?
