#!/bin/sh
# Builds bench/armral_fft against ArmRAL and libdsp_fft.
#   ARMRAL=<armral source dir with include/ and the built libarmral.a>
#   BUILD=<cpu-dsp fft build dir>  CC=<C compiler>  CXX=<C++ driver for linking>
# Cross:  CC=aarch64-linux-gnu-gcc CXX=<aarch64 g++> LDFLAGS=-static
# Native: CC=gcc CXX=g++
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
: "${ARMRAL:?set ARMRAL}" "${BUILD:?set BUILD}"
CC=${CC:-gcc}; CXX=${CXX:-g++}
LIB=${ARMRAL_LIB:-$ARMRAL/build/libarmral.a}
$CC -O2 -I"$ARMRAL/include" -I"$here/include" -I"$here/test" -c "$here/bench/armral_fft.c" -o "$BUILD/armral_fft.o"
$CC -O2 -c "$here/test/ref_dft.c" -o "$BUILD/ref_dft.o"
$CXX $LDFLAGS "$BUILD/armral_fft.o" "$BUILD/ref_dft.o" "$BUILD/libdsp_fft.a" "$LIB" -lm -o "$BUILD/armral_fft"
echo "$BUILD/armral_fft"
