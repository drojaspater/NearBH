#!/bin/bash
# run_convergence.sh -- run the 2D Bondi problem at several resolutions.
# Adapted from KHARMA's own regression test, tests/bondi/run.sh.
#
# Usage (from an empty run folder):
#     bash run_convergence.sh
#
# Each run writes only its first and final dump (output0/dt is huge),
# into its own folder run_<N>/.

KHARMA=${KHARMA:-$HOME/codes/kharma}     # where you cloned KHARMA
THREADS=${THREADS:-4}                    # OpenMP threads to use

for res in 16 24 32 48 64; do
    half=$(( res / 2 ))                  # 2x2 meshblocks, as in the official test
    echo "Running ${res}x${res} ..."
    "$KHARMA/run.sh" -nt "$THREADS" -d "run_${res}" \
        -i "$KHARMA/pars/bondi/bondi.par" \
        parthenon/time/tlim=50 \
        parthenon/output0/dt=1000 \
        parthenon/output0/single_precision_output=false \
        parthenon/mesh/nx1=$res parthenon/mesh/nx2=$res parthenon/mesh/nx3=1 \
        parthenon/meshblock/nx1=$half parthenon/meshblock/nx2=$half parthenon/meshblock/nx3=1 \
        > "log_${res}.txt" 2>&1
    echo "   exit code $?   (log in log_${res}.txt)"
done
