cmake_minimum_required(VERSION 3.16)
project(nr5g C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O3")

option(CPUFEC_NATIVE "x86: tune for the build machine (-march=native); binaries may not run elsewhere" OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  add_compile_options(-mcpu=cortex-a55)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  if(CPUFEC_NATIVE)
    add_compile_options(-march=native)
  else()
    add_compile_options(-msse4.2)
  endif()
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

add_library(nr5g STATIC
  src/bits.c src/crc.c src/crc_tables.c src/tables.c
  src/ldpc_graph.c src/ldpc_rm.c src/ldpc_enc.c src/ldpc_dec.c
  src/polar.c src/polar_dec.c src/polar_ctrl.c src/uci_small.c
  src/lte_tables.c src/lte_turbo.c src/lte_turbo_dec.c
  src/dvb_tables.c src/dvb.c)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  enable_language(ASM)
  target_sources(nr5g PRIVATE src/ldpc_dec_a55.S src/lte_turbo_a55.S src/enc_a55.S)
endif()
option(CPUFEC_SVE "aarch64: add SVE kernels (256/512-bit), chosen at run time" ON)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND CPUFEC_SVE)
  target_sources(nr5g PRIVATE src/ldpc_dec_sve256.c src/ldpc_dec_sve512.c)
  set_source_files_properties(src/ldpc_dec_sve256.c PROPERTIES COMPILE_OPTIONS
                              "-mcpu=neoverse-v1;-msve-vector-bits=256")
  set_source_files_properties(src/ldpc_dec_sve512.c PROPERTIES COMPILE_OPTIONS
                              "-mcpu=a64fx;-msve-vector-bits=512")
  target_compile_definitions(nr5g PRIVATE NR5G_SVE)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(nr5g PRIVATE src/ldpc_dec_avx2.c src/lte_turbo_dec_avx2.c src/ldpc_dec_avx512.c)
  set_source_files_properties(src/ldpc_dec_avx2.c src/lte_turbo_dec_avx2.c
                              PROPERTIES COMPILE_OPTIONS "-mavx2")
  set_source_files_properties(src/ldpc_dec_avx512.c
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw")
endif()
target_include_directories(nr5g PUBLIC include PRIVATE src)

find_package(Threads REQUIRED)
add_executable(bler_ldpc test/bler_ldpc.c)
target_link_libraries(bler_ldpc nr5g m Threads::Threads)
target_include_directories(bler_ldpc PRIVATE src)

add_executable(bench_dvb bench/bench_dvb.c)
target_link_libraries(bench_dvb nr5g m)
add_executable(bench_dvb_enc bench/bench_dvb_enc.c)
target_link_libraries(bench_dvb_enc nr5g)
add_executable(bench_turbo bench/bench_turbo.c)
target_link_libraries(bench_turbo nr5g m)
add_executable(bench_polar bench/bench_polar.c)
target_link_libraries(bench_polar nr5g m)
add_executable(bench_ldpc bench/bench_ldpc.c)
target_link_libraries(bench_ldpc nr5g m)
add_executable(bench_misc bench/bench_misc.c)
target_link_libraries(bench_misc nr5g m)

add_executable(bler_dvb test/bler_dvb.c)
target_link_libraries(bler_dvb nr5g m Threads::Threads)
target_include_directories(bler_dvb PRIVATE src)
add_executable(bler_turbo test/bler_turbo.c)
target_link_libraries(bler_turbo nr5g m)
add_executable(bler_polar test/bler_polar.c)
target_link_libraries(bler_polar nr5g m)

enable_testing()
foreach(t test_ldpc test_vectors test_polar test_turbo test_dvb)
  add_executable(${t} test/${t}.c)
  target_link_libraries(${t} nr5g m)
  target_include_directories(${t} PRIVATE src)
  add_test(NAME ${t} COMMAND ${t} ${CMAKE_SOURCE_DIR}/test/vectors)
endforeach()
add_executable(test_misc test/test_misc.c)
target_link_libraries(test_misc nr5g m)
target_include_directories(test_misc PRIVATE src)
add_test(NAME test_misc COMMAND test_misc)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND CMAKE_C_COMPILER_ID STREQUAL "GNU")
  # Cortex-A55: LDP Q issues as 6 load cycles against 1 per LDR Q.
  set_source_files_properties(src/crc.c src/bits.c src/uci_small.c PROPERTIES
                              COMPILE_OPTIONS "--param=aarch64-ldp-policy=never")
endif()
