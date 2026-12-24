# cpu-dsp sync library: receiver synchronisation and detection.
# Builds standalone (cmake -S sync -B build-sync) or as a subdirectory of
# the cpu-dsp root (add_subdirectory(sync)).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(cpudsp_sync VERSION 0.1.0 LANGUAGES C)
  include(GNUInstallDirs)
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
  set(DSP_SYNC_STANDALONE ON)
else()
  set(DSP_SYNC_STANDALONE OFF)
endif()
set(DSP_SYNC_VERSION 0.1.0)

set(_aarch64 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(_aarch64 ON)
endif()

add_library(dsp_sync_core OBJECT
  src/cpu.c src/fft.c src/seq.c src/pss.c src/pss_kern.c src/sss.c src/pbch.c
  src/cfo.c src/prach.c src/dvbs2.c src/meas.c)
if(_aarch64 AND NOT CMAKE_C_FLAGS MATCHES "DSP_SYNC_NO_SIMD|NR5G_NO_SIMD")
  enable_language(ASM)
  target_sources(dsp_sync_core PRIVATE src/pss_a55.S)
endif()
target_include_directories(dsp_sync_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                           PRIVATE src)
set_target_properties(dsp_sync_core PROPERTIES C_VISIBILITY_PRESET hidden)
if(BUILD_SHARED_LIBS)
  set_target_properties(dsp_sync_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Tests, benchmarks and tools reach into internals.
add_library(dsp_sync_internal STATIC $<TARGET_OBJECTS:dsp_sync_core>)
target_include_directories(dsp_sync_internal PUBLIC include PRIVATE src)
target_link_libraries(dsp_sync_internal PUBLIC m)

# The library for applications: libdsp_sync.a (.so with BUILD_SHARED_LIBS).
# In the static archive the hidden internal symbols are made local, so only
# dsp_sync_* can be linked against.
add_library(dsp_sync $<TARGET_OBJECTS:dsp_sync_core>)
add_library(cpudsp::sync ALIAS dsp_sync)
target_link_libraries(dsp_sync PRIVATE m)
target_include_directories(dsp_sync PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(dsp_sync PROPERTIES C_VISIBILITY_PRESET hidden EXPORT_NAME sync
                      VERSION ${DSP_SYNC_VERSION} SOVERSION 0)
option(DSP_SYNC_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND DSP_SYNC_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_all ${CMAKE_CURRENT_BINARY_DIR}/dsp_sync_all.o)
  add_custom_command(TARGET dsp_sync POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_all}
            -Wl,--whole-archive $<TARGET_FILE:dsp_sync> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:dsp_sync>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:dsp_sync> ${_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:dsp_sync>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS dsp_sync EXPORT cpudspSyncTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dsp/sync.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dsp)
install(EXPORT cpudspSyncTargets NAMESPACE cpudsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp-sync)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cpudsp-syncConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/cpudspSyncTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cpudsp-syncConfigVersion.cmake
                                 VERSION ${DSP_SYNC_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpudsp-syncConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cpudsp-syncConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp-sync)
configure_file(cmake/cpudsp-sync.pc.in ${CMAKE_CURRENT_BINARY_DIR}/cpudsp-sync.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpudsp-sync.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

# Tests
foreach(t test_sync_basic test_sync_pss test_sync_sss test_sync_cfo test_sync_prach test_sync_dvbs2)
  add_executable(${t} test/${t}.c test/ref.c)
  target_link_libraries(${t} dsp_sync_internal m)
  target_include_directories(${t} PRIVATE src test)
  add_test(NAME ${t} COMMAND ${t})
endforeach()
# fewer Monte-Carlo trials under emulation (test_sync_pss: ~8 min at 40 under qemu)
if(CMAKE_CROSSCOMPILING)
  set_tests_properties(test_sync_pss PROPERTIES TIMEOUT 1500)
endif()
add_executable(test_sync_api test/test_sync_api.c)
target_link_libraries(test_sync_api dsp_sync m)
add_test(NAME test_sync_api COMMAND test_sync_api)

# Benchmarks (timing on hardware only; never under qemu)
add_executable(bench_sync bench/bench_sync.c)
target_link_libraries(bench_sync dsp_sync_internal m)
target_include_directories(bench_sync PRIVATE src)
