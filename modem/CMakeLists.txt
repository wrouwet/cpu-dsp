# cpu-dsp modulation library (libdsp_modem, CMake target cpudsp::modem):
# constellation mapping and soft demapping for 5G NR, LTE and DVB-S2/S2X.
# Works standalone (cmake -S modem) and as add_subdirectory(modem) from the
# cpu-dsp root, where the tests also run end to end with the cpu-fec
# decoders.
cmake_minimum_required(VERSION 3.16)
project(cpudsp_modem VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_C_STANDARD 11)
  set(CMAKE_C_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(CMAKE_C_FLAGS_RELEASE "-O3")
endif()

# -ffp-contract=off: the scalar model and the NEON kernels use explicit
# fused multiply-adds in the same places, so results are bit-identical.
set(_modem_opts -Wall -Wextra -Wno-unused-parameter -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # Armv8.2-A (SQRDMLAH for the APSK metrics), scheduled for the A55.
  list(APPEND _modem_opts -mcpu=cortex-a55)
endif()

set(_modem_src src/modem.c src/demod_qam.c src/demod_apsk.c src/nr_const.c src/dvb_const.c)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  list(APPEND _modem_src src/map_neon.c)
endif()

add_library(dsp_modem_core OBJECT ${_modem_src})
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND CMAKE_C_COMPILER_ID STREQUAL "GNU")
  # The APSK kernels keep up to 64 metric vectors live; GCC's Cortex-A78
  # tuning allocates and schedules them better, which (llvm-mca, traced)
  # is faster on the A55 too: 256APSK cs16 250 -> 182 cycles/symbol.
  set_source_files_properties(src/demod_apsk.c PROPERTIES COMPILE_OPTIONS "-mtune=cortex-a78")
endif()
target_compile_options(dsp_modem_core PRIVATE ${_modem_opts})
target_include_directories(dsp_modem_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> PRIVATE src)
set_target_properties(dsp_modem_core PROPERTIES C_VISIBILITY_PRESET hidden)
if(BUILD_SHARED_LIBS)
  set_target_properties(dsp_modem_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Tests, benchmarks and tools reach into internals.
add_library(dsp_modem_internal STATIC $<TARGET_OBJECTS:dsp_modem_core>)
target_include_directories(dsp_modem_internal PUBLIC include PRIVATE src)
target_link_libraries(dsp_modem_internal PUBLIC m)

# The library for applications: libdsp_modem.a (or .so). In the static
# archive the hidden internal symbols are made local, so only dsp_mod_* and
# dsp_demod_* can be linked against.
add_library(dsp_modem $<TARGET_OBJECTS:dsp_modem_core>)
add_library(cpudsp::modem ALIAS dsp_modem)
target_link_libraries(dsp_modem PRIVATE m)
target_include_directories(dsp_modem PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(dsp_modem PROPERTIES C_VISIBILITY_PRESET hidden EXPORT_NAME modem
                      VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
option(DSP_MODEM_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND DSP_MODEM_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_all ${CMAKE_CURRENT_BINARY_DIR}/dsp_modem_all.o)
  add_custom_command(TARGET dsp_modem POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_all}
            -Wl,--whole-archive $<TARGET_FILE:dsp_modem> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:dsp_modem>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:dsp_modem> ${_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:dsp_modem>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS dsp_modem EXPORT cpudspModemTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dsp/modem.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dsp)
install(EXPORT cpudspModemTargets NAMESPACE cpudsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_modem)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_modemConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/cpudspModemTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cpudsp_modemConfigVersion.cmake
                                 COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_modemConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_modemConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_modem)
configure_file(dsp_modem.pc.in ${CMAKE_CURRENT_BINARY_DIR}/dsp_modem.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dsp_modem.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# ---- tests and benchmarks
enable_testing()
add_executable(test_modem test/test_modem.c)
target_compile_options(test_modem PRIVATE ${_modem_opts})
target_link_libraries(test_modem dsp_modem_internal m)
target_include_directories(test_modem PRIVATE src)
add_test(NAME test_modem COMMAND test_modem)

add_executable(bench_modem bench/bench_modem.c)
target_compile_options(bench_modem PRIVATE ${_modem_opts})
target_link_libraries(bench_modem dsp_modem_internal m)
target_include_directories(bench_modem PRIVATE src)

# End-to-end error rates with the cpu-fec decoders (only inside cpu-dsp).
if(TARGET nr5g_internal)
  find_package(Threads REQUIRED)
  add_executable(bler_modem test/bler_modem.c)
  target_compile_options(bler_modem PRIVATE ${_modem_opts})
  target_link_libraries(bler_modem dsp_modem_internal nr5g_internal m Threads::Threads)
endif()

# One call between two markers, for tools/trace_mca.py (AArch64 only).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  add_executable(trace_modem bench/trace_modem.c)
  target_link_libraries(trace_modem dsp_modem_internal m)
endif()
