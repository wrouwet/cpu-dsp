# Builds the example against an installed libdsp_ofdm:
#   cmake -S ofdm/examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(dsp_ofdm_example C)
find_package(dsp_ofdm REQUIRED)
add_executable(pdsch_slot pdsch_slot.c)
target_link_libraries(pdsch_slot PRIVATE cpudsp::ofdm m)
