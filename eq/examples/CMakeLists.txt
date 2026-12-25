# Builds the example against an installed dsp_eq:
#   cmake -S eq/examples -B build-eqex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(dsp_eq_example C)
find_package(cpudsp_eq REQUIRED)
add_executable(eq_example eq_example.c)
target_link_libraries(eq_example PRIVATE cpudsp::eq m)
