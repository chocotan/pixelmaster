cmake_minimum_required(VERSION 3.28)
project(pixelmaster_halide_u1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(PM_HALIDE_TARGET "host-cuda-cuda_capability_86" CACHE STRING "Pinned Halide U1 target")

if(NOT PM_HALIDE_TARGET STREQUAL "host-cuda-cuda_capability_86")
  message(FATAL_ERROR "PixelMaster U1 only accepts host-cuda-cuda_capability_86")
endif()

find_package(Halide 21.0.0 EXACT REQUIRED)

add_halide_generator(pm_u1_generators
  SOURCES generator/pm_generators.cpp)

add_halide_runtime(pm_u1_runtime
  TARGETS ${PM_HALIDE_TARGET})

add_halide_library(pm_u1_candidate
  FROM pm_u1_generators
  GENERATOR pm_u1_candidate
  FUNCTION_NAME pm_u1_candidate
  USE_RUNTIME pm_u1_runtime
  TARGETS ${PM_HALIDE_TARGET}
  HEADER PM_U1_HEADER
  STMT PM_U1_STMT
  DEVICE_CODE PM_U1_DEVICE_CODE)

add_library(pm_candidate_bridge STATIC runtime/candidate_bridge.cpp)
target_link_libraries(pm_candidate_bridge PRIVATE pm_u1_candidate)
target_compile_options(pm_candidate_bridge PRIVATE -Wall -Wextra -Wpedantic)

add_custom_target(pm_u1_artifacts ALL
  DEPENDS pm_u1_runtime pm_u1_candidate pm_candidate_bridge
          ${PM_U1_HEADER} ${PM_U1_STMT} ${PM_U1_DEVICE_CODE})
