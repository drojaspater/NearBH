#!/bin/bash
source "$(dirname "$0")/../../scripts/environment.sh"
python "$TOOLS/configure-igrmonty.py" "$SOURCE"
python "$ROOT/synchrotron/scripts/prepare-synchrotron.py" --source "$SOURCE"
SOURCE="$ROOT/work/synchrotron-bondi/igrmonty-synch-src"
BUILD="$ROOT/work/synchrotron-bondi/build-synch"
cmake -S "$SOURCE" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DMODEL=iharm -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DHDF5_ROOT="$CONDA_PREFIX" \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=$CONDA_PREFIX/bin/ld64.lld -L$CONDA_PREFIX/lib -Wl,-rpath,$CONDA_PREFIX/lib"
cmake --build "$BUILD" --parallel "${NPROC:-4}"
ctest --test-dir "$BUILD" --output-on-failure
cp "$BUILD/grmonty" "$ROOT/work/synchrotron-bondi/igrmonty-synch"
"$CC" "$ROOT/synchrotron/scripts/check-synch-emissivity.c" "$BUILD/CMakeFiles/grmonty.dir/src/jnu_mixed.c.o" \
  -o "$ROOT/work/synchrotron-bondi/check-synch-emissivity" \
  -I"$SOURCE/src" -I"$SOURCE/model/iharm" -I"$CONDA_PREFIX/include" \
  -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" -fopenmp -lgsl -lgslcblas -lm \
  -fuse-ld="$CONDA_PREFIX/bin/ld64.lld"
"$ROOT/work/synchrotron-bondi/check-synch-emissivity" > "$ROOT/work/synchrotron-bondi/emissivity-check.csv"
python "$ROOT/synchrotron/scripts/validate-synch-emissivity.py"
