cmake_minimum_required(VERSION 3.16)
project(cpufec VERSION 0.9.0 LANGUAGES C)

include(GNUInstallDirs)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_FLAGS_RELEASE "-O3")

option(CPUFEC_NATIVE "x86: tune for the build machine (-march=native); binaries may not run elsewhere" OFF)
set(CPUFEC_ARM_CPU cortex-a55 CACHE STRING "aarch64: -mcpu for the C code (Armv8.2-A or later)")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  add_compile_options(-mcpu=${CPUFEC_ARM_CPU})
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  if(CPUFEC_NATIVE)
    add_compile_options(-march=native)
  else()
    add_compile_options(-msse4.2)
  endif()
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

# All library code, compiled once with hidden visibility: only the declarations
# in include/ (wrapped in visibility push(default)) are exported.
add_library(nr5g_core OBJECT
  src/core.c src/bits.c src/crc.c src/crc_tables.c src/tables.c src/harq.c
  src/ldpc_graph.c src/ldpc_rm.c src/ldpc_enc.c src/ldpc_dec.c src/ldpc_syn.c
  src/polar.c src/polar_dec.c src/polar_ctrl.c src/uci_small.c
  src/lte_tables.c src/lte_turbo.c src/lte_turbo_dec.c
  src/dvb_tables.c src/dvb.c)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  enable_language(ASM)
  target_sources(nr5g_core PRIVATE src/ldpc_dec_a55.S src/ldpc_dec_a78.S src/lte_turbo_a55.S src/enc_a55.S)
endif()
option(CPUFEC_SVE "aarch64: add SVE kernels (256/512-bit), chosen at run time" ON)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND CPUFEC_SVE)
  target_sources(nr5g_core PRIVATE src/ldpc_dec_sve256.c src/ldpc_dec_sve512.c)
  set_source_files_properties(src/ldpc_dec_sve256.c PROPERTIES COMPILE_OPTIONS
                              "-mcpu=neoverse-v1;-msve-vector-bits=256")
  set_source_files_properties(src/ldpc_dec_sve512.c PROPERTIES COMPILE_OPTIONS
                              "-mcpu=a64fx;-msve-vector-bits=512")
  target_compile_definitions(nr5g_core PRIVATE NR5G_SVE)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(nr5g_core PRIVATE src/ldpc_dec_avx2.c src/lte_turbo_dec_avx2.c src/ldpc_dec_avx512.c)
  set_source_files_properties(src/ldpc_dec_avx2.c src/lte_turbo_dec_avx2.c
                              PROPERTIES COMPILE_OPTIONS "-mavx2")
  set_source_files_properties(src/ldpc_dec_avx512.c
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw")
endif()
target_include_directories(nr5g_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                           PRIVATE src)
set_target_properties(nr5g_core PROPERTIES C_VISIBILITY_PRESET hidden)
if(BUILD_SHARED_LIBS)
  set_target_properties(nr5g_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Tests, benchmarks and tools in this repository reach into internals.
add_library(nr5g_internal STATIC $<TARGET_OBJECTS:nr5g_core>)
target_include_directories(nr5g_internal PUBLIC include PRIVATE src)

# The library for applications: libnr5g.a (or libnr5g.so with
# -DBUILD_SHARED_LIBS=ON). In the static archive the hidden internal symbols
# are made local, so only nr5g_*, lte_* and dvb_* can be linked against.
add_library(nr5g $<TARGET_OBJECTS:nr5g_core>)
add_library(cpufec::nr5g ALIAS nr5g)
target_link_libraries(nr5g PRIVATE m)
target_include_directories(nr5g PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                       $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(nr5g PROPERTIES C_VISIBILITY_PRESET hidden
                      VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
option(CPUFEC_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND CPUFEC_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_all ${CMAKE_CURRENT_BINARY_DIR}/nr5g_all.o)
  add_custom_command(TARGET nr5g POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_all}
            -Wl,--whole-archive $<TARGET_FILE:nr5g> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:nr5g>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:nr5g> ${_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:nr5g>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS nr5g EXPORT cpufecTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT cpufecTargets NAMESPACE cpufec:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpufec)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cpufecConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/cpufecTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cpufecConfigVersion.cmake
                                 COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpufecConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cpufecConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpufec)
configure_file(cmake/cpufec.pc.in ${CMAKE_CURRENT_BINARY_DIR}/cpufec.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpufec.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

find_package(Threads REQUIRED)
add_executable(bler_ldpc test/bler_ldpc.c)
target_link_libraries(bler_ldpc nr5g_internal m Threads::Threads)
target_include_directories(bler_ldpc PRIVATE src)

add_executable(bench_dvb bench/bench_dvb.c)
target_link_libraries(bench_dvb nr5g_internal m)
add_executable(bench_dvb_enc bench/bench_dvb_enc.c)
target_link_libraries(bench_dvb_enc nr5g_internal)
add_executable(bench_turbo bench/bench_turbo.c)
target_link_libraries(bench_turbo nr5g_internal m)
add_executable(bench_polar bench/bench_polar.c)
target_link_libraries(bench_polar nr5g_internal m)
add_executable(bench_ldpc bench/bench_ldpc.c)
target_link_libraries(bench_ldpc nr5g_internal m)
add_executable(bench_misc bench/bench_misc.c)
target_link_libraries(bench_misc nr5g_internal m)

add_executable(bler_dvb test/bler_dvb.c)
target_link_libraries(bler_dvb nr5g_internal m Threads::Threads)
target_include_directories(bler_dvb PRIVATE src)
add_executable(bler_turbo test/bler_turbo.c)
target_link_libraries(bler_turbo nr5g_internal m)
add_executable(bler_polar test/bler_polar.c)
target_link_libraries(bler_polar nr5g_internal m)

enable_testing()
foreach(t test_ldpc test_vectors test_polar test_turbo test_dvb test_harq)
  add_executable(${t} test/${t}.c)
  target_link_libraries(${t} nr5g_internal m)
  target_include_directories(${t} PRIVATE src)
  add_test(NAME ${t} COMMAND ${t} ${CMAKE_SOURCE_DIR}/test/vectors)
endforeach()
# AArch64: run the decoders once more with each kernel family forced
# (CPUFEC_CORE, see src/core.c); results must not change.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  foreach(t test_ldpc test_dvb test_vectors)
    foreach(c little big)
      add_test(NAME ${t}_${c} COMMAND ${t} ${CMAKE_SOURCE_DIR}/test/vectors)
      set_tests_properties(${t}_${c} PROPERTIES ENVIRONMENT CPUFEC_CORE=${c})
    endforeach()
  endforeach()
endif()
add_executable(test_misc test/test_misc.c)
target_link_libraries(test_misc nr5g_internal m)
target_include_directories(test_misc PRIVATE src)
add_test(NAME test_misc COMMAND test_misc)
include(CheckCCompilerFlag)
check_c_compiler_flag("--param=aarch64-ldp-policy=never" CPUFEC_HAVE_LDP_POLICY)   # GCC >= 14
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND CPUFEC_HAVE_LDP_POLICY)
  # Cortex-A55: LDP Q issues as 6 load cycles against 1 per LDR Q.
  set_source_files_properties(src/crc.c src/bits.c src/uci_small.c PROPERTIES
                              COMPILE_OPTIONS "--param=aarch64-ldp-policy=never")
endif()

# cpu-dsp FFT library (fft/), built with the rest when present
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/fft/CMakeLists.txt)
  add_subdirectory(fft)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/filter/CMakeLists.txt)
  add_subdirectory(filter)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/sync/CMakeLists.txt AND NOT CPUDSP_NO_SYNC)
  add_subdirectory(sync)   # receiver synchronisation library (sync/README.md)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/ofdm/CMakeLists.txt)
  add_subdirectory(ofdm)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/eq/CMakeLists.txt)   # channel estimation and equalization
  add_subdirectory(eq)
endif()
# cpu-dsp modulation library (modem/), built with the rest when present
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/modem/CMakeLists.txt)
  add_subdirectory(modem)
endif()
