#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
    echo "Usage: bash $0 TESTS_DIR EMB_DIR ARTIFACTS NEW_OUTPUT_DIR" >&2
    exit 2
fi

tests=$1
emb=$2
artifacts=$3
out=$4
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py=${PY:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

mkdir -- "$out"
terms=$out/terms
mix=$out/mix
mkdir -- "$terms"

"$py" -B "$stage/fp2_svd.py" --tests-dir "$tests" --emb-dir "$emb" --out "$terms" pub2 priv2
"$py" -B "$stage/save_lr.py" --emb-dir "$emb" --out "$terms" pub2 priv2
"$py" -B "$stage/joint_lr.py" --emb-dir "$emb" --out "$terms" pub2 priv2
"$py" -B "$stage/arc_grid.py" --emb-dir "$emb" --out "$terms" \
    --tag fp2 --seeds 0,1,2,3,4 --fp2 0.7 pub2 priv2
"$py" -B "$stage/arc_grid.py" --emb-dir "$emb" --out "$terms" \
    --tag fp2big --seeds 0,1,2,3,4 --fp2 0.7 --hid 2048 --drop 0.5 --ep 60 pub2 priv2

mix_status=0
"$py" -B "$stage/make_fp2mix.py" --terms "$terms" --out "$mix" --reference "$artifacts/terms" || mix_status=$?
if [ "$mix_status" -ne 0 ]; then
    # GPU retraining can exceed the archived tolerance. Both new matrices are needed to continue.
    if [ "$mix_status" -ne 1 ] || [ ! -s "$mix/arcg_fp2mix_pub2.npz" ] || [ ! -s "$mix/arcg_fp2mix_priv2.npz" ]; then
        exit "$mix_status"
    fi
    echo "Recomputed ArcFace mixes differ from the archived scores." >&2
fi
cp -- "$mix/"*.npz "$terms/"
cp -R -- "$artifacts/e2" "$out/e2"
"$py" -B "$stage/reproduce_stack2.py" --artifacts "$out" --out "$out/submission_player.csv"
