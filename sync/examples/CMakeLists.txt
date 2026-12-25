# Builds the example against an installed cpu-dsp sync library:
#   cmake -S sync/examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(cpudsp_sync_example C)
find_package(cpudsp-sync REQUIRED)
add_executable(cell_search cell_search.c)
target_link_libraries(cell_search PRIVATE cpudsp::sync m)
