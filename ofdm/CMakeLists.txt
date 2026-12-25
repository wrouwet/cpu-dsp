# libdsp_ofdm: OFDM resource grid, precoding and sequences (cpu-dsp).
# Standalone:  cmake -S ofdm -B build-ofdm
# Subproject:  add_subdirectory(ofdm)  -> target cpudsp::ofdm
cmake_minimum_required(VERSION 3.16)
project(dsp_ofdm VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_C_STANDARD 11)
  set(CMAKE_C_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(CMAKE_C_FLAGS_RELEASE "-O3")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    add_compile_options(-mcpu=cortex-a55)
  endif()
  add_compile_options(-Wall -Wextra -Wno-unused-parameter)
  enable_testing()
endif()

set(OFDM_SOURCES
  src/gold.c src/seq_tables.c src/sequences.c src/tune.c
  src/precode.c src/precode_a55.c src/precode_a78.c src/codebook_tables.c src/layer.c src/grid.c src/symbol.c)

add_library(dsp_ofdm_core OBJECT ${OFDM_SOURCES})
target_include_directories(dsp_ofdm_core
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE src)
set_target_properties(dsp_ofdm_core PROPERTIES C_VISIBILITY_PRESET hidden C_STANDARD 11)
if(BUILD_SHARED_LIBS)
  set_target_properties(dsp_ofdm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  enable_language(ASM)
  target_sources(dsp_ofdm_core PRIVATE src/gold_a55.S)
  # Kernels with both a Cortex-A55 and a Cortex-A78 schedule (chosen at run
  # time, src/tune.c): same ISA (Armv8.2-A), different scheduling model.
  foreach(_k precode)
    set_source_files_properties(src/${_k}_a55.c PROPERTIES COMPILE_OPTIONS "-mtune=cortex-a55")
    set_source_files_properties(src/${_k}_a78.c PROPERTIES COMPILE_OPTIONS "-mtune=cortex-a78")
  endforeach()
endif()

# Tests, benchmarks and tools reach into internals.
add_library(dsp_ofdm_internal STATIC $<TARGET_OBJECTS:dsp_ofdm_core>)
target_include_directories(dsp_ofdm_internal PUBLIC include PRIVATE src)
target_link_libraries(dsp_ofdm_internal PUBLIC m)

# The library for applications: libdsp_ofdm.a (or .so with BUILD_SHARED_LIBS).
add_library(dsp_ofdm $<TARGET_OBJECTS:dsp_ofdm_core>)
add_library(cpudsp::ofdm ALIAS dsp_ofdm)
target_link_libraries(dsp_ofdm PRIVATE m)
target_include_directories(dsp_ofdm PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(dsp_ofdm PROPERTIES C_VISIBILITY_PRESET hidden EXPORT_NAME ofdm
                      VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
option(DSP_OFDM_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND DSP_OFDM_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_ofdm_all ${CMAKE_CURRENT_BINARY_DIR}/dsp_ofdm_all.o)
  add_custom_command(TARGET dsp_ofdm POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_ofdm_all}
            -Wl,--whole-archive $<TARGET_FILE:dsp_ofdm> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_ofdm_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:dsp_ofdm>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:dsp_ofdm> ${_ofdm_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:dsp_ofdm>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS dsp_ofdm EXPORT dsp_ofdmTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dsp/ofdm.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dsp)
install(EXPORT dsp_ofdmTargets NAMESPACE cpudsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dsp_ofdm)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/dsp_ofdmConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/dsp_ofdmTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/dsp_ofdmConfigVersion.cmake
                                 VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dsp_ofdmConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/dsp_ofdmConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/dsp_ofdm)
configure_file(dsp_ofdm.pc.in ${CMAKE_CURRENT_BINARY_DIR}/dsp_ofdm.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dsp_ofdm.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# Tests (run under qemu-aarch64 when cross-compiling).
foreach(t test_seq test_grid test_precode test_symbol)
  add_executable(ofdm_${t} test/${t}.c)
  target_link_libraries(ofdm_${t} dsp_ofdm_internal m)
  target_include_directories(ofdm_${t} PRIVATE src)
  add_test(NAME ofdm_${t} COMMAND ofdm_${t} ${CMAKE_CURRENT_SOURCE_DIR}/test/vectors)
endforeach()

add_executable(ofdm_bench bench/bench_ofdm.c)
target_link_libraries(ofdm_bench dsp_ofdm_internal m)
target_include_directories(ofdm_bench PRIVATE src)
target_compile_options(ofdm_bench PRIVATE -Wno-missing-field-initializers)

# The example links the public library only (checks the exported API).
add_executable(ofdm_example examples/pdsch_slot.c)
target_link_libraries(ofdm_example cpudsp::ofdm m)
add_test(NAME ofdm_example COMMAND ofdm_example)
