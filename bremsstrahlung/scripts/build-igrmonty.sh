#!/bin/bash
source "$(dirname "$0")/../../scripts/environment.sh"
python "$TOOLS/configure-igrmonty.py" "$SOURCE"
cmake -S "$SOURCE" -B "$SOURCE/build-harmenv" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DMODEL=iharm -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DHDF5_ROOT="$CONDA_PREFIX" \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=$CONDA_PREFIX/bin/ld64.lld -L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib"
cmake --build "$SOURCE/build-harmenv" --parallel "${NPROC:-4}"
ctest --test-dir "$SOURCE/build-harmenv" --output-on-failure
cp "$SOURCE/build-harmenv/grmonty" "$SOURCE/igrmonty-bondi"
echo "Built: $SOURCE/igrmonty-bondi"
