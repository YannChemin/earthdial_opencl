# libedcl: EarthDial (InternViT-300M + Phi-3-mini) on OpenCL, and the edcl
# command.
# SPDX-License-Identifier: Unlicense
cmake_minimum_required(VERSION 3.16)
project(edcl VERSION 0.1.0 LANGUAGES C)

include(GNUInstallDirs)
set(SOVERSION 0)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenCL REQUIRED)
find_package(GDAL REQUIRED)
find_package(CURL REQUIRED)
find_package(OpenMP COMPONENTS C)
find_package(PkgConfig)
# Host BLAS for the cpu profile's prefill (the system libblas.so.3, which
# Debian points at OpenBLAS when it is installed).
option(EDCL_BLAS "Use a host BLAS for cpu-profile prefill" ON)
if(EDCL_BLAS)
  if(PkgConfig_FOUND)
    pkg_check_modules(BLAS IMPORTED_TARGET blas)
  endif()
  if(NOT BLAS_FOUND)
    message(FATAL_ERROR "EDCL_BLAS is ON but pkg-config finds no blas "
                        "(install libopenblas-dev or pass -DEDCL_BLAS=OFF)")
  endif()
  find_path(CBLAS_INCLUDE_DIR cblas.h PATHS ${BLAS_INCLUDE_DIRS}
            PATH_SUFFIXES openblas)
  if(NOT CBLAS_INCLUDE_DIR)
    message(FATAL_ERROR "EDCL_BLAS is ON but cblas.h is missing")
  endif()
endif()

set(KERNEL_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common.cl
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/gemm.cl
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/norm_rope.cl
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/attention.cl
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/attn_gemm.cl)
string(REPLACE ";" "\\;" KERNEL_LIST "${KERNEL_SOURCES}")
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
  COMMAND ${CMAKE_COMMAND} "-DIN=${KERNEL_LIST}"
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
  DEPENDS ${KERNEL_SOURCES} cmake/embed_kernels.cmake
  COMMENT "Embedding OpenCL kernels")

set(EDCL_SOURCES
  src/ocl.c src/quant.c src/json.c src/convert.c src/weights.c
  src/tokenizer.c src/model.c src/progress.c src/download.c src/preprocess.c
  src/chat.c src/tasks.c src/bench.c src/blas.c
  ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)

# Objects shared by the library and the unit tests (which use internal
# functions hidden in the shared library).
add_library(edcl_obj OBJECT ${EDCL_SOURCES})
target_include_directories(edcl_obj PUBLIC include src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(edcl_obj PRIVATE _GNU_SOURCE EDCL_BUILDING)
target_compile_options(edcl_obj PRIVATE -O3 -Wall -Wextra
                       -Wno-unused-parameter -Wno-sign-compare)
set_target_properties(edcl_obj PROPERTIES C_VISIBILITY_PRESET hidden)
target_link_libraries(edcl_obj PUBLIC OpenCL::OpenCL GDAL::GDAL CURL::libcurl m)
if(OpenMP_C_FOUND)
  target_link_libraries(edcl_obj PUBLIC OpenMP::OpenMP_C)
endif()
if(EDCL_BLAS)
  target_compile_definitions(edcl_obj PRIVATE EDCL_HAVE_BLAS)
  target_include_directories(edcl_obj PRIVATE ${CBLAS_INCLUDE_DIR})
  target_link_libraries(edcl_obj PUBLIC PkgConfig::BLAS)
endif()

add_library(edcl SHARED $<TARGET_OBJECTS:edcl_obj>)
target_include_directories(edcl PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(edcl PRIVATE OpenCL::OpenCL GDAL::GDAL CURL::libcurl m)
if(OpenMP_C_FOUND)
  target_link_libraries(edcl PRIVATE OpenMP::OpenMP_C)
endif()
if(EDCL_BLAS)
  target_link_libraries(edcl PRIVATE PkgConfig::BLAS)
endif()
set_target_properties(edcl PROPERTIES VERSION ${PROJECT_VERSION}
                      SOVERSION ${SOVERSION})

add_executable(edcl_cli cli/edcl.c)
set_target_properties(edcl_cli PROPERTIES OUTPUT_NAME edcl)
target_link_libraries(edcl_cli PRIVATE edcl)

enable_testing()
foreach(t kernels)
  add_executable(test_${t} tests/test_${t}.c)
  target_link_libraries(test_${t} PRIVATE edcl_obj)
  add_test(NAME ${t} COMMAND test_${t})
endforeach()
# Helpers driven by the Python tests.
foreach(t tok_dump convert_tool prep_dump dbg_dump)
  add_executable(${t} tests/${t}.c)
  target_link_libraries(${t} PRIVATE edcl_obj)
endforeach()
add_test(NAME python COMMAND ${CMAKE_COMMAND} -E env
         EDCL_LIBRARY=$<TARGET_FILE:edcl>
         PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python
         python3 -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/python/tests
         ${CMAKE_CURRENT_SOURCE_DIR}/tests/convert_test.py)

# Installation: library, header, command, man pages, pkg-config file and
# CMake package configuration (find_package(edcl) -> edcl::edcl).
install(TARGETS edcl EXPORT edclTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES include/edcl.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS edcl_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(PROGRAMS tools/edcl-convert.py DESTINATION ${CMAKE_INSTALL_BINDIR}
        RENAME edcl-convert)
install(FILES doc/edcl.1 doc/edcl-convert.1
        DESTINATION ${CMAKE_INSTALL_MANDIR}/man1)
install(FILES doc/libedcl.3 DESTINATION ${CMAKE_INSTALL_MANDIR}/man3)

configure_file(cmake/edcl.pc.in ${CMAKE_CURRENT_BINARY_DIR}/edcl.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/edcl.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

include(CMakePackageConfigHelpers)
set(EDCL_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/edcl)
install(EXPORT edclTargets NAMESPACE edcl:: DESTINATION ${EDCL_CMAKE_DIR})
configure_package_config_file(cmake/edclConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/edclConfig.cmake
  INSTALL_DESTINATION ${EDCL_CMAKE_DIR})
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/edclConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/edclConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/edclConfigVersion.cmake
        DESTINATION ${EDCL_CMAKE_DIR})
