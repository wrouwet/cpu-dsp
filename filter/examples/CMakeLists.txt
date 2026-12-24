# Builds the example against an installed cpu-dsp filter library:
#   cmake -S filter/examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(dsp_filter_example C)
find_package(cpudsp_filter REQUIRED)
add_executable(frontend frontend.c)
target_link_libraries(frontend PRIVATE cpudsp::filter m)
