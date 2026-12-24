# cpu-dsp filtering, resampling and fronthaul library (libdsp_filter,
# CMake target cpudsp::filter). Works standalone (cmake -S filter) and as
# add_subdirectory(filter) from the cpu-dsp root.
cmake_minimum_required(VERSION 3.16)
project(cpudsp_filter VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_C_STANDARD 11)
  set(CMAKE_C_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(CMAKE_C_FLAGS_RELEASE "-O3")
endif()

set(_filt_opts -Wall -Wextra -Wno-unused-parameter)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # Armv8.2-A, scheduled for the Cortex-A55 (the A78 variants are chosen
  # at run time, see docs/api.md).
  list(APPEND _filt_opts -mcpu=cortex-a55)
endif()

set(_filt_src src/cpu.c src/fir.c src/resamp.c src/filt_tables.c src/conv.c src/fe.c src/oran.c)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  enable_language(ASM)
  list(APPEND _filt_src src/filt_neon.c src/oran_neon.c src/fir_a55.S)
endif()

include(CheckCCompilerFlag)
check_c_compiler_flag("--param=aarch64-ldp-policy=never" DSP_FILTER_HAVE_LDP_POLICY)   # GCC >= 14
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND DSP_FILTER_HAVE_LDP_POLICY)
  # Cortex-A55: LDP Q issues as 6 load cycles against 1 per LDR Q.
  set_source_files_properties(src/filt_neon.c src/oran_neon.c src/conv.c src/fe.c src/resamp.c src/fir.c PROPERTIES
                              COMPILE_OPTIONS "--param=aarch64-ldp-policy=never")
endif()
add_library(dsp_filter_core OBJECT ${_filt_src})
target_compile_options(dsp_filter_core PRIVATE ${_filt_opts})
target_include_directories(dsp_filter_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> PRIVATE src)
set_target_properties(dsp_filter_core PROPERTIES C_VISIBILITY_PRESET hidden)
if(BUILD_SHARED_LIBS)
  set_target_properties(dsp_filter_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Tests, benchmarks and tools reach into internals.
add_library(dsp_filter_internal STATIC $<TARGET_OBJECTS:dsp_filter_core>)
target_include_directories(dsp_filter_internal PUBLIC include src)
target_link_libraries(dsp_filter_internal PUBLIC m)

# The library for applications: libdsp_filter.a (or .so). In the static
# archive the hidden internal symbols are made local, so only dsp_filt_*
# and dsp_fh_* can be linked against.
add_library(dsp_filter $<TARGET_OBJECTS:dsp_filter_core>)
add_library(cpudsp::filter ALIAS dsp_filter)
target_link_libraries(dsp_filter PRIVATE m)
target_include_directories(dsp_filter PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                             $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(dsp_filter PROPERTIES C_VISIBILITY_PRESET hidden EXPORT_NAME filter
                      VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
option(DSP_FILTER_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND DSP_FILTER_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_all ${CMAKE_CURRENT_BINARY_DIR}/dsp_filter_all.o)
  add_custom_command(TARGET dsp_filter POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_all}
            -Wl,--whole-archive $<TARGET_FILE:dsp_filter> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:dsp_filter>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:dsp_filter> ${_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:dsp_filter>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS dsp_filter EXPORT cpudspFilterTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dsp/filter.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dsp)
install(EXPORT cpudspFilterTargets NAMESPACE cpudsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_filter)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_filterConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/cpudspFilterTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cpudsp_filterConfigVersion.cmake
                                 COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_filterConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_filterConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_filter)
configure_file(cmake/dsp_filter.pc.in ${CMAKE_CURRENT_BINARY_DIR}/dsp_filter.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dsp_filter.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

enable_testing()
foreach(t test_fir test_resamp test_conv test_fh test_fe)
  add_executable(${t} test/${t}.c test/ref.c)
  target_link_libraries(${t} dsp_filter_internal m)
  add_test(NAME filter_${t} COMMAND ${t})
endforeach()
add_executable(test_filter_api test/test_api.c)
target_link_libraries(test_filter_api dsp_filter m)
add_test(NAME filter_test_api COMMAND test_filter_api)

add_executable(bench_filter bench/bench_filter.c)
target_link_libraries(bench_filter dsp_filter_internal m)
add_executable(filt_trace tools/filt_trace.c)
target_link_libraries(filt_trace dsp_filter m)
