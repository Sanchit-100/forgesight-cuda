cmake_minimum_required(VERSION 3.18)
project(ForgeSight VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(FORGESIGHT_BUILD_GPU "Build the CUDA application and GPU tests" ON)

add_library(forgesight_core
  src/image.cc
  src/dataset.cc
  src/pipeline_cpu.cc
  src/report.cc)
target_include_directories(forgesight_core PUBLIC include)
if(MSVC)
  target_compile_options(forgesight_core PRIVATE /W4 /permissive-)
else()
  target_compile_options(forgesight_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(forgesight_core_tests tests/core_test.cc)
  target_link_libraries(forgesight_core_tests PRIVATE forgesight_core)
  add_test(NAME core COMMAND forgesight_core_tests)
endif()

if(FORGESIGHT_BUILD_GPU)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(forgesight src/main.cc src/pipeline_cuda.cu)
  target_link_libraries(forgesight PRIVATE forgesight_core CUDA::cudart_static)
  set_target_properties(forgesight PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_RUNTIME_LIBRARY Static)
  if(MSVC)
    target_compile_options(forgesight PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
  else()
    target_compile_options(forgesight PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
  endif()
  if(BUILD_TESTING)
    add_test(NAME cuda COMMAND forgesight self-test)
    set_tests_properties(cuda PROPERTIES LABELS "gpu")
    add_test(NAME cli_help COMMAND forgesight --help)
    add_test(NAME cli_invalid COMMAND forgesight inspect --batch-size 0)
    add_test(NAME cli_unknown COMMAND forgesight nonexistent --help)
    set_tests_properties(cli_invalid cli_unknown PROPERTIES WILL_FAIL TRUE)
  endif()
endif()
