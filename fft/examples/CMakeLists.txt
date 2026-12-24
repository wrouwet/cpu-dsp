# Builds the example against an installed cpu-dsp FFT library:
#   cmake -S fft/examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(dsp_fft_example C)
find_package(cpudsp_fft REQUIRED)
add_executable(ofdm_dfts ofdm_dfts.c)
target_link_libraries(ofdm_dfts PRIVATE cpudsp::fft m)
