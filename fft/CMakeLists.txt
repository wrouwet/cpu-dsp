# cpu-dsp FFT library (libdsp_fft, CMake target cpudsp::fft).
# Works standalone (cmake -S fft) and as add_subdirectory(fft) from the
# cpu-dsp root.
cmake_minimum_required(VERSION 3.16)
project(cpudsp_fft VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_C_STANDARD 11)
  set(CMAKE_C_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(CMAKE_C_FLAGS_RELEASE "-O3")
endif()

# -ffp-contract=off: the C kernels must round exactly like the generated
# assembly (no implicit multiply-add fusion), so all core choices agree bit
# for bit.
set(_fft_opts -Wall -Wextra -Wno-unused-parameter -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # Armv8.2-A (RDM for the Q15 multiplies); scheduled for the A55 unless a
  # file says otherwise.
  list(APPEND _fft_opts -mcpu=cortex-a55)
endif()

set(_fft_src src/fft_plan.c src/fft_scalar.c)
# -DDSP_FFT_NO_SIMD (or the repository-wide -DNR5G_NO_SIMD) in CMAKE_C_FLAGS:
# portable build without the NEON engines
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND NOT CMAKE_C_FLAGS MATCHES "NO_SIMD")
  enable_language(ASM)
  list(APPEND _fft_src src/fft_neon_f32.c src/fft_neon_s16.c src/fft_neon_real.c src/fft_a55.S)
endif()

add_library(dsp_fft_core OBJECT ${_fft_src})
target_compile_options(dsp_fft_core PRIVATE ${_fft_opts})
target_include_directories(dsp_fft_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> PRIVATE src)
set_target_properties(dsp_fft_core PROPERTIES C_VISIBILITY_PRESET hidden)
if(BUILD_SHARED_LIBS)
  set_target_properties(dsp_fft_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Tests, benchmarks and tools reach into internals.
add_library(dsp_fft_internal STATIC $<TARGET_OBJECTS:dsp_fft_core>)
target_include_directories(dsp_fft_internal PUBLIC include PRIVATE src)
target_link_libraries(dsp_fft_internal PUBLIC m)

# The library for applications: libdsp_fft.a (or .so). In the static
# archive the hidden internal symbols are made local, so only dsp_fft_*
# can be linked against.
add_library(dsp_fft $<TARGET_OBJECTS:dsp_fft_core>)
add_library(cpudsp::fft ALIAS dsp_fft)
target_link_libraries(dsp_fft PRIVATE m)
target_include_directories(dsp_fft PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(dsp_fft PROPERTIES C_VISIBILITY_PRESET hidden EXPORT_NAME fft
                      VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
option(DSP_FFT_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND DSP_FFT_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_all ${CMAKE_CURRENT_BINARY_DIR}/dsp_fft_all.o)
  add_custom_command(TARGET dsp_fft POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_all}
            -Wl,--whole-archive $<TARGET_FILE:dsp_fft> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_all}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:dsp_fft>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:dsp_fft> ${_all}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:dsp_fft>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS dsp_fft EXPORT cpudspFftTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dsp/fft.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dsp)
install(EXPORT cpudspFftTargets NAMESPACE cpudsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_fft)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_fftConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/cpudspFftTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cpudsp_fftConfigVersion.cmake
                                 COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_fftConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_fftConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_fft)
configure_file(cmake/dsp_fft.pc.in ${CMAKE_CURRENT_BINARY_DIR}/dsp_fft.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dsp_fft.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

enable_testing()
add_executable(test_fft test/test_fft.c test/ref_dft.c)
target_link_libraries(test_fft dsp_fft_internal m)
add_test(NAME test_fft COMMAND test_fft)
add_executable(test_fft_api test/test_fft_api.c)
target_link_libraries(test_fft_api dsp_fft m)
add_test(NAME test_fft_api COMMAND test_fft_api)

add_executable(bench_fft bench/bench_fft.c)
target_link_libraries(bench_fft dsp_fft_internal m)
add_executable(fft_trace tools/fft_trace.c)
target_link_libraries(fft_trace dsp_fft_internal m)
