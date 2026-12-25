# Builds the example against installed cpu-dsp libraries:
#   cmake -S modem/examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(dsp_modem_example C)
find_package(cpudsp_modem REQUIRED)
find_package(cpufec REQUIRED)
add_executable(modem_ldpc modem_ldpc.c)
target_link_libraries(modem_ldpc PRIVATE cpudsp::modem cpufec::nr5g m)
