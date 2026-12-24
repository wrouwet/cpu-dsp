# dsp_eq: channel estimation and MIMO equalization (cpu-dsp).
# Builds standalone (cmake -S eq -B build-eq) or through add_subdirectory(eq)
# from the cpu-dsp root, where it inherits the root's compile options.
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(cpudsp_eq VERSION 0.1.0 LANGUAGES C)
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
  set(DSPEQ_TOP ON)
else()
  set(DSPEQ_TOP OFF)
endif()
set(DSPEQ_VERSION 0.1.0)

add_library(dsp_eq_core OBJECT src/eq_mimo.c src/chest.c)
target_include_directories(dsp_eq_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                           PRIVATE src)
set_target_properties(dsp_eq_core PROPERTIES C_VISIBILITY_PRESET hidden)
if(BUILD_SHARED_LIBS)
  set_target_properties(dsp_eq_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Tests and benchmarks reach into internals.
add_library(dsp_eq_internal STATIC $<TARGET_OBJECTS:dsp_eq_core>)
target_include_directories(dsp_eq_internal PUBLIC include PRIVATE src)
target_link_libraries(dsp_eq_internal PUBLIC m)

# The library for applications: libdsp_eq.a (or .so). In the static archive
# the hidden internal symbols are made local, so only dsp_eq_* links.
add_library(dsp_eq $<TARGET_OBJECTS:dsp_eq_core>)
add_library(cpudsp::eq ALIAS dsp_eq)
target_link_libraries(dsp_eq PRIVATE m)
target_include_directories(dsp_eq PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(dsp_eq PROPERTIES C_VISIBILITY_PRESET hidden EXPORT_NAME eq
                      VERSION ${DSPEQ_VERSION} SOVERSION 0)
option(DSPEQ_LOCALIZE "static library: make internal symbols local (needs objcopy)" ON)
if(NOT BUILD_SHARED_LIBS AND DSPEQ_LOCALIZE AND CMAKE_OBJCOPY AND NOT APPLE)
  set(_eqall ${CMAKE_CURRENT_BINARY_DIR}/dsp_eq_all.o)
  add_custom_command(TARGET dsp_eq POST_BUILD
    COMMAND ${CMAKE_C_COMPILER} -nostdlib -r -o ${_eqall}
            -Wl,--whole-archive $<TARGET_FILE:dsp_eq> -Wl,--no-whole-archive
    COMMAND ${CMAKE_OBJCOPY} --localize-hidden ${_eqall}
    COMMAND ${CMAKE_COMMAND} -E remove $<TARGET_FILE:dsp_eq>
    COMMAND ${CMAKE_AR} qc $<TARGET_FILE:dsp_eq> ${_eqall}
    COMMAND ${CMAKE_RANLIB} $<TARGET_FILE:dsp_eq>
    VERBATIM)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS dsp_eq EXPORT cpudsp_eqTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/dsp/eq.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dsp)
install(EXPORT cpudsp_eqTargets NAMESPACE cpudsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_eq)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_eqConfig.cmake
     "include(\${CMAKE_CURRENT_LIST_DIR}/cpudsp_eqTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/cpudsp_eqConfigVersion.cmake
                                 VERSION ${DSPEQ_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_eqConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cpudsp_eqConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cpudsp_eq)
configure_file(dsp_eq.pc.in ${CMAKE_CURRENT_BINARY_DIR}/dsp_eq.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dsp_eq.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

add_executable(eq_test test/test_eq.c)
target_link_libraries(eq_test dsp_eq_internal m)
add_test(NAME eq_test COMMAND eq_test 1)
add_executable(eq_bench bench/bench_eq.c)
target_link_libraries(eq_bench dsp_eq_internal m)
