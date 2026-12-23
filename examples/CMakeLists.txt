# Builds the example against an installed cpu-fec:
#   cmake -S examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(cpufec_example C)
find_package(cpufec REQUIRED)
add_executable(nr_chains nr_chains.c)
target_link_libraries(nr_chains PRIVATE cpufec::nr5g m)
