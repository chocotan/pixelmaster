cmake_minimum_required(VERSION 3.28)
project(pixelmaster_readable_contracts LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Halide 21.0.0 EXACT REQUIRED)

# Deliberately independent of production AOT until native inputs are verified.
set(_assets "${CMAKE_CURRENT_LIST_DIR}/../../assets/pixcake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_assets}/SilkWorm.frag" "${_assets}/SilkWorm.vert")
file(SHA256 "${_assets}/SilkWorm.frag" _fragment_sha)
file(SHA256 "${_assets}/SilkWorm.vert" _vertex_sha)
if(NOT _fragment_sha STREQUAL "60b0064706258fb5c45fd8719f262a9f762172e86778a72b31a4aa4b18eaafca" OR
   NOT _vertex_sha STREQUAL "98381b580bb713a61c017d106bb4acb6c03e0a483708eaa9655748307711fa11")
  message(FATAL_ERROR "Original SilkWorm shader copies do not match their verified source")
endif()

add_executable(pm_silkworm_contract ../silkworm_contract.cpp)
target_link_libraries(pm_silkworm_contract PRIVATE Halide::Halide)
target_compile_options(pm_silkworm_contract PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
enable_testing()
foreach(backend cpu cuda opencl)
  add_test(NAME pm_silkworm_${backend}_contract COMMAND pm_silkworm_contract ${backend})
endforeach()

# SharpnessSkin: numeric-only until the original sampling/grid inputs are closed.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_assets}/SharpnessWithMask.frag" "${_assets}/SharpnessWithMask.vert"
  "${_assets}/SimpleGauss.frag" "${_assets}/SimpleGauss.vert")
foreach(_pair
    "SharpnessWithMask.frag|08e2b5f0a7f54dd1866336a2889277221575c1225cb8944907fc99ea985c0653"
    "SharpnessWithMask.vert|ffe10136b11abca35023b15f324567cabac4d38f10b1d7153a491a52b6649830"
    "SimpleGauss.frag|3df0b37445f3acfb4977e84dcf865bb24ceadddaedffde06b3072eb428ea743f"
    "SimpleGauss.vert|da9f83c6e74d908ee5b4ba8c7779e633b4a118c28749fb58f250e0ab92b624ca")
  string(REPLACE "|" ";" _fields "${_pair}")
  list(GET _fields 0 _name)
  list(GET _fields 1 _expected)
  file(SHA256 "${_assets}/${_name}" _actual)
  if(NOT _actual STREQUAL _expected)
    message(FATAL_ERROR "Original ${_name} shader copy does not match its verified source")
  endif()
endforeach()

add_executable(pm_skin_sharpness_contract ../skin_sharpness_contract.cpp)
target_link_libraries(pm_skin_sharpness_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_sharpness_contract PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_skin_sharpness_${backend}_contract COMMAND pm_skin_sharpness_contract ${backend})
endforeach()
