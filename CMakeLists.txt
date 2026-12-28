cmake_minimum_required(VERSION 3.21)
project(vecindex VERSION 0.1.0 DESCRIPTION "Embeddable nearest-neighbour vector search"
  LANGUAGES CXX)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

option(VECINDEX_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(VECINDEX_BUILD_BENCHMARKS "Build the benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(VECINDEX_BUILD_EXAMPLES "Build the examples" ${PROJECT_IS_TOP_LEVEL})
option(VECINDEX_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
set(VECINDEX_SANITIZE "" CACHE STRING "Sanitizers to use, e.g. thread or address,undefined")

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)
add_library(vecindex INTERFACE)
add_library(vecindex::vecindex ALIAS vecindex)
target_compile_features(vecindex INTERFACE cxx_std_20)
target_link_libraries(vecindex INTERFACE Threads::Threads)
target_include_directories(vecindex INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

function(vecindex_program name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE vecindex)
  set_target_properties(${name} PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${name} PRIVATE /W4 $<$<BOOL:${VECINDEX_WARNINGS_AS_ERRORS}>:/WX>)
  else()
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
      $<$<BOOL:${VECINDEX_WARNINGS_AS_ERRORS}>:-Werror>)
    if(VECINDEX_SANITIZE)
      target_compile_options(${name} PRIVATE -fsanitize=${VECINDEX_SANITIZE}
        -fno-sanitize-recover=all -fno-omit-frame-pointer)
      target_link_options(${name} PRIVATE -fsanitize=${VECINDEX_SANITIZE})
    endif()
  endif()
endfunction()

if(VECINDEX_BUILD_TESTS)
  enable_testing()
  vecindex_program(vecindex_tests tests/tests.cpp)
  add_test(NAME vecindex_tests COMMAND vecindex_tests)
  set_tests_properties(vecindex_tests PROPERTIES TIMEOUT 300)
endif()
if(VECINDEX_BUILD_BENCHMARKS)
  vecindex_program(vecindex_benchmark benchmarks/benchmark.cpp)
endif()
if(VECINDEX_BUILD_EXAMPLES)
  vecindex_program(vecindex_documents examples/documents.cpp)
endif()

install(TARGETS vecindex EXPORT vecindexTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT vecindexTargets NAMESPACE vecindex::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecindex)
configure_package_config_file(cmake/vecindexConfig.cmake.in vecindexConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecindex)
write_basic_package_version_file(vecindexConfigVersion.cmake
  COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/vecindexConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/vecindexConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vecindex)
