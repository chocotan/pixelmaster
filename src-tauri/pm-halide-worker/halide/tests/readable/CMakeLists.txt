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

# SharpnessSkin: numeric-only until original source/mask/sampling inputs are closed.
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

# EyeWhiten consumers: explicit nearest-even profile, independent of production AOT.
foreach(component eye_whiten eye_whiten_affine eye_whiten_warp eye_whiten_affine_warp eye_whiten_eye_consumer)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -Wall -Wextra -Wpedantic
    -ffp-contract=off -fno-fast-math -frounding-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend})
  endforeach()
endforeach()

# Host geometry only; original face/template producers remain supplied inputs.
add_executable(pm_silkworm_mesh_contract ../silkworm_mesh_contract.cpp)
target_compile_options(pm_silkworm_mesh_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_silkworm_mesh_contract COMMAND pm_silkworm_mesh_contract)

add_executable(pm_silkworm_runtime_contract ../silkworm_runtime_contract.cpp)
target_compile_options(pm_silkworm_runtime_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_silkworm_runtime_contract COMMAND pm_silkworm_runtime_contract)

# EyeWhiten optimized gain: explicit supplied-input FMA profile, production-unused.
add_executable(pm_eye_whiten_gain_fma_contract ../eye_whiten_gain_fma_contract.cpp)
target_link_libraries(pm_eye_whiten_gain_fma_contract PRIVATE Halide::Halide)
target_compile_options(pm_eye_whiten_gain_fma_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_eye_whiten_gain_fma_${backend}_contract COMMAND pm_eye_whiten_gain_fma_contract ${backend})
endforeach()

# SkinAdjust: independent converted-F64 ratio and queried-F32 consumer boundaries.
add_executable(pm_skin_adjust_control_contract ../skin_adjust_control_contract.cpp)
target_link_libraries(pm_skin_adjust_control_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_adjust_control_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_skin_adjust_control_${backend}_contract COMMAND pm_skin_adjust_control_contract ${backend})
endforeach()

# Selected SharpnessSkin changed-source geometry only; no pixel or Halide dependency.
add_executable(pm_skin_sharpness_runtime_contract ../skin_sharpness_runtime_contract.cpp)
target_compile_options(pm_skin_sharpness_runtime_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_skin_sharpness_runtime_contract COMMAND pm_skin_sharpness_runtime_contract)

# SkinAdjust native scalar export: finite supplied F32, production-unused.
add_executable(pm_skin_adjust_export_contract ../skin_adjust_export_contract.cpp)
target_link_libraries(pm_skin_adjust_export_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_adjust_export_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_skin_adjust_export_${backend}_contract COMMAND pm_skin_adjust_export_contract ${backend})
endforeach()

# Supplied BrightEye ROI quad only; no renderer, pixel graph or Halide dependency.
add_executable(pm_bright_eye_geometry_contract ../bright_eye_geometry_contract.cpp)
target_compile_options(pm_bright_eye_geometry_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_bright_eye_geometry_contract COMMAND pm_bright_eye_geometry_contract)

# Supplied BrightEye projection only; no renderer, pixel graph or Halide dependency.
add_executable(pm_bright_eye_projection_contract ../bright_eye_projection_contract.cpp)
target_compile_options(pm_bright_eye_projection_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_bright_eye_projection_contract COMMAND pm_bright_eye_projection_contract)

# Selected supplied BrightEye controls and parent scalars; no production adapter.
add_executable(pm_bright_eye_controls_contract ../bright_eye_controls_contract.cpp)
target_compile_options(pm_bright_eye_controls_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_bright_eye_controls_contract COMMAND pm_bright_eye_controls_contract)

# Selected supplied BrightEye scalar uniforms; no renderer or Halide dependency.
add_executable(pm_bright_eye_uniforms_contract ../bright_eye_uniforms_contract.cpp)
target_compile_options(pm_bright_eye_uniforms_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_bright_eye_uniforms_contract COMMAND pm_bright_eye_uniforms_contract)

# FaceHighlight: literal program28 point arithmetic with already resolved samples.
add_executable(pm_face_highlight_contract ../face_highlight_contract.cpp)
target_link_libraries(pm_face_highlight_contract PRIVATE Halide::Halide)
target_compile_options(pm_face_highlight_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_face_highlight_${backend}_contract COMMAND pm_face_highlight_contract ${backend})
endforeach()

# Selected8068 supplied remapper-entry F32 only; no renderer or Halide dependency.
add_executable(pm_face_highlight_controls_contract ../face_highlight_controls_contract.cpp)
target_compile_options(pm_face_highlight_controls_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_face_highlight_controls_contract COMMAND pm_face_highlight_controls_contract)

# Selected fresh8068 key3-only attenuation; input starts after demographics, no pixel engine.
add_executable(pm_face_highlight_factors_contract ../face_highlight_factors_contract.cpp)
target_compile_options(pm_face_highlight_factors_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_face_highlight_factors_contract COMMAND pm_face_highlight_factors_contract)

# Supplied GrayU8 op2 only; the original mask image producer remains unqualified.
add_executable(pm_face_highlight_compare_contract ../face_highlight_compare_contract.cpp)
target_link_libraries(pm_face_highlight_compare_contract PRIVATE Halide::Halide)
target_compile_options(pm_face_highlight_compare_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_face_highlight_compare_${backend}_contract COMMAND pm_face_highlight_compare_contract ${backend})
endforeach()

# Positive-I32 cap only; its dimension-one result does not certify pixel storage.
add_executable(pm_face_highlight_radius_contract ../face_highlight_radius_contract.cpp)
target_compile_options(pm_face_highlight_radius_contract PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME pm_face_highlight_radius_contract COMMAND pm_face_highlight_radius_contract)

# Supplied256F32 histogram to F64 cutoff; no image producer or production adapter.
add_executable(pm_face_highlight_cutoff_contract ../face_highlight_cutoff_contract.cpp)
target_compile_options(pm_face_highlight_cutoff_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_face_highlight_cutoff_contract COMMAND pm_face_highlight_cutoff_contract)

# Selected8068 mask-input table, derived from the original nearest-even initializer.
add_executable(pm_face_highlight_input_lut_contract ../face_highlight_input_lut_contract.cpp)
target_compile_options(pm_face_highlight_input_lut_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
add_test(NAME pm_face_highlight_input_lut_contract COMMAND pm_face_highlight_input_lut_contract)

# Supplied GrayU8/mask histogram under normal intended memset semantics; no producer binding.
add_executable(pm_face_highlight_histogram_contract ../face_highlight_histogram_contract.cpp)
target_link_libraries(pm_face_highlight_histogram_contract PRIVATE Halide::Halide)
target_compile_options(pm_face_highlight_histogram_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math -frounding-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_face_highlight_histogram_${backend}_contract COMMAND pm_face_highlight_histogram_contract ${backend})
endforeach()

# Original SurfaceBlur sampled F32 formulas; independent of production AOT.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_assets}/SurfaceBlur.frag" "${_assets}/SurfaceBlurBasic.frag")
file(SHA256 "${_assets}/SurfaceBlur.frag" _surface_blur_sha)
file(SHA256 "${_assets}/SurfaceBlurBasic.frag" _surface_blur_basic_sha)
if(NOT _surface_blur_sha STREQUAL "436d2a17c5ae7fdfc7c600401994dfbee3d1030529e8be9462ce115132b441dd" OR
   NOT _surface_blur_basic_sha STREQUAL "3ccaf5b6284d5726ea4f2fbfe050a98b2347abfb39c0b81f5a8e9d0cfaef79f1")
  message(FATAL_ERROR "Original SurfaceBlur shader copies do not match their verified source")
endif()
add_executable(pm_surface_blur_contract ../surface_blur_contract.cpp)
target_link_libraries(pm_surface_blur_contract PRIVATE Halide::Halide)
target_compile_options(pm_surface_blur_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_surface_blur_${backend}_contract COMMAND pm_surface_blur_contract ${backend})
endforeach()

# Original MatteRefinementMix blends all four channels, including alpha.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_assets}/MatteRefinementMix.frag")
file(SHA256 "${_assets}/MatteRefinementMix.frag" _matte_refinement_sha)
if(NOT _matte_refinement_sha STREQUAL "7608af374afa3202bbf3d741fe8e6e8e4d69a90f713882e40ca73114f87bd809")
  message(FATAL_ERROR "Original MatteRefinementMix.frag SHA mismatch")
endif()
add_executable(pm_matte_refinement_contract ../matte_refinement_contract.cpp)
target_link_libraries(pm_matte_refinement_contract PRIVATE Halide::Halide)
target_compile_options(pm_matte_refinement_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_matte_refinement_${backend}_contract COMMAND pm_matte_refinement_contract ${backend})
endforeach()

# Original hue/max/min function kernels; no Gamma/ProPhoto production pipeline.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_assets}/SkinRetuneHsl.frag" "${_assets}/SkinRetuneHslPalette.frag")
file(SHA256 "${_assets}/SkinRetuneHsl.frag" _skin_hsl_sha)
file(SHA256 "${_assets}/SkinRetuneHslPalette.frag" _skin_hsl_palette_sha)
if(NOT _skin_hsl_sha STREQUAL "6ede2cd967579f6e42d224f5d110d8299df3647cd26ac1eab06857e30a273ec0" OR
   NOT _skin_hsl_palette_sha STREQUAL "5aca70b405faa6d01012a83aa88e4dff78641cce0eab31ff4d5f43830b03cf6b")
  message(FATAL_ERROR "Original SkinRetuneHsl shader copies do not match frozen sources")
endif()
add_executable(pm_skin_hsl_contract ../skin_hsl_contract.cpp)
target_link_libraries(pm_skin_hsl_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_hsl_contract PRIVATE -Wall -Wextra -Wpedantic
  -O2 -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_skin_hsl_${backend}_contract COMMAND pm_skin_hsl_contract ${backend})
endforeach()

# Raw shaders are exact packaged resources; this does not establish SharpnessSkin binding.
foreach(_pair
    "SharpnessRawLuma.frag|c0c31c033047ffbb4ae6736b0f51f7f1fefd6de2c13630e7854eb38bd46013e2"
    "SharpnessRawGauss.frag|63ac5e25a91d179bac95415a113cd0ebf9026cf7212eaae371738ec2dcc5de87"
    "SharpnessRawCompose.frag|2a612e48124c8c2edb2ac1608d52794a3da908698dc0bda83daeeca5db434e03")
  string(REPLACE "|" ";" _fields "${_pair}")
  list(GET _fields 0 _name)
  list(GET _fields 1 _expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_name}")
  file(SHA256 "${_assets}/${_name}" _actual)
  if(NOT _actual STREQUAL _expected)
    message(FATAL_ERROR "Original ${_name} shader bytes changed")
  endif()
endforeach()
add_executable(pm_sharpness_raw_contract ../sharpness_raw_contract.cpp)
target_link_libraries(pm_sharpness_raw_contract PRIVATE Halide::Halide)
target_compile_options(pm_sharpness_raw_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_sharpness_raw_${backend}_contract COMMAND pm_sharpness_raw_contract ${backend})
endforeach()

# Full supplied HSL color chains reuse the original HSL asset guards above.
add_executable(pm_skin_hsl_pipeline_contract ../skin_hsl_pipeline_contract.cpp)
target_link_libraries(pm_skin_hsl_pipeline_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_hsl_pipeline_contract PRIVATE -Wall -Wextra -Wpedantic
  -O2 -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_skin_hsl_pipeline_${backend}_contract COMMAND pm_skin_hsl_pipeline_contract ${backend})
endforeach()

# Original gradient/exponential mask; unrelated to the 8068 LUT effect binding.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_assets}/HightLightEnhanceMask.frag")
file(SHA256 "${_assets}/HightLightEnhanceMask.frag" _highlight_mask_sha)
if(NOT _highlight_mask_sha STREQUAL "4ef63993facc1139512669344045888d4f755b9e10edb475c386ea4c636f04a3")
  message(FATAL_ERROR "Original HightLightEnhanceMask.frag shader bytes changed")
endif()
add_executable(pm_highlight_mask_contract ../highlight_mask_contract.cpp)
target_link_libraries(pm_highlight_mask_contract PRIVATE Halide::Halide)
target_compile_options(pm_highlight_mask_contract PRIVATE -Wall -Wextra -Wpedantic
  -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_highlight_mask_${backend}_contract COMMAND pm_highlight_mask_contract ${backend})
endforeach()

# Original skin filter shader identities; standalone components do not enable production.
foreach(_skin_filter_pin
  "FacialSmoothBoxBlur.frag|1b20f8210225793e71d1a08ab86ad97d0f9806e163cf77c541155cba670dd335"
  "FacialSmoothProcess.frag|b7bff3854e188511ca8a43d4a853724eeb8e6c19fdeb364466d281d462ac5d7f"
  "FacialSmoothProcessSimple.frag|34812cb591483f135d8845c082bd489305b2577b0d6edb90599d50a2ac5f3532"
  "FacialSmoothProcessV2.frag|b73026908b481e9974d03487078c3b594b345b35658cf39bc589995f53f80780"
  "RetouchFoggyMeanBlur.frag|fd37279f70400dc15bdf637eb5af69bdcc583893cc31715fcff6f835442b00dd"
  "RetouchFoggyMergeMaskToAlpha.frag|67fe7f8a14a23e449625d52c774399a277c5a643344894749cd6e19b3e6cc29f"
  "RetouchFoggyProcessAdvance.frag|658666f0c54ead0d8e0bddc8f5d564c52c64a4f893d4cf5b456ba40babbc338e"
  "RetouchFoggyProcessSimple.frag|2bd23a01c3849eddfd710f7c7535a8f1b3b8d03f7c20758a02ba3e4c706664a5"
  "RetouchFoggyProcessSimpleWithMask.frag|c8f99e56dff009eb37cb5ab174e9286bfa9b27ca57060c2e77502f5dfe92b2f9"
  "RetouchFoggyVariance.frag|9144d62dd913cd4acd0338628aafaf72f13ab2a80af0f25ad31ed4dd0e1aac72"
  "HessianBlur.frag|34336f5199e39bb7b7ecf84b184c21c173dad2102478c2973940b76329342e95"
  "RetouchHessianProcess.frag|07df3dd3c943a32f09f6fa0fd465ce5d3e818d0ce9be4c2be69c7bde3c6616e8"
  "RetouchTextureGuide.frag|468093c685615b275cb06f23a0751cd640b316833d2dd000301793e24d9c6497"
  "RetouchTextureProcessNormal.frag|b87074d2ee32ed845937a764e02a06077d854bbe5a68c1b3c41eb88d1f26a5de"
  "RetouchTextureProcessWithMask.frag|da4abd89cc66489a754ebad6b4f48c6f6fcf959aa2f6e69969bc4b6aa824523b"
  "RetouchTextureProcessWithTwoMask.frag|e8b9ce38afc2ad632c4bcbfa21f099451909cb518e8913d1cb885268c2c67ea2"
  "SkinRetuneBrightness.frag|4bfe73c3b2c54f8116c456e6bb800a92a6641ffa914f4a5a84c45864ccf8030e"
  "AIFillLightPostProcess.frag|48ef49d87773fabd7c6edbea6ce4222bc9a508c515669369531593faa8813c46"
  "AISoftLightPostProcess.frag|de01c69bb9ed240d5c124f8d2a028c955dbdf47625b81ba0309ef9de00d97e52"
  "SpotlessProcessNormal.frag|d23e69c49295a40cb1f9f4f005d0ed78cb128a3f8f3eab11dc6b9fad0c22f36d"
  "SpotlessProcessWithSkinMask.frag|b049130c80ffc3af87b8b516ffd6f37eac89b1af4e05a34020beacb84170f568")
  string(REPLACE "|" ";" _skin_filter_pair "${_skin_filter_pin}")
  list(GET _skin_filter_pair 0 _skin_filter_name)
  list(GET _skin_filter_pair 1 _skin_filter_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_skin_filter_name}")
  file(SHA256 "${_assets}/${_skin_filter_name}" _skin_filter_actual)
  if(NOT _skin_filter_actual STREQUAL _skin_filter_expected)
    message(FATAL_ERROR "Original ${_skin_filter_name} shader bytes changed")
  endif()
endforeach()
foreach(_skin_component skin_postprocess skin_smooth skin_foggy skin_texture)
  add_executable(pm_${_skin_component}_contract ../${_skin_component}_contract.cpp)
  target_link_libraries(pm_${_skin_component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${_skin_component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    if(_skin_component STREQUAL "skin_texture")
      add_test(NAME pm_${_skin_component}_${backend}_contract COMMAND pm_${_skin_component}_contract --backend ${backend})
    else()
      add_test(NAME pm_${_skin_component}_${backend}_contract COMMAND pm_${_skin_component}_contract ${backend})
    endif()
  endforeach()
endforeach()

# Original supplied LUT/curve sources; raw compiler defects remain documented.
foreach(_lut_source_pin
  "LUT_3D.frag|a3a41a00b64b61fd5a0ca2085428e03c8994ff48d5f01078c50a6e3226393436"
  "LUT_3DWithMask.frag|75d50142f819406c01582b54a4bc7d10c5448c89676eda94699bcabe8593d6d2"
  "LUT_3DWithTwoMask.frag|c19ac077f53f1af338dcdab9a742bc4c213d5fc423dc74a21e107219778e9455"
  "LUT_3D_1024_32.frag|f40e84e058da3b7b9f4286ca6eac6503b392ba8ba2b73f349d9090e44b4dd094"
  "LUT_3D_1024_32WithMask.frag|30664b340bfa66ef10615bc556cadf1d0634367411cea78f8c3f5ce04fda9ec6"
  "LUT_3D_1024_32WithTwoMask.frag|ee3a2e5a1a1b57f037ba1020aae7e8de4dcf5b4520a3de8eb7d2feee0cdb0402"
  "LUT_3D_256_16.frag|30fafc4a6cabcfd5bb8d62d725d21b19f90100a81b30db8a37e3563e6224a690"
  "LUT_3D_256_16WithMask.frag|93805fc4be8de68389d1fd37b101ec0c42a8d7ed01f0662427b259b72fc64e4c"
  "LUT_3D_256_16WithTwoMask.frag|d9537a1475c9a976793d6a1b72bd14829c7fe1ffbc7d51b900499507469e40fc"
  "LUT_3D_Lite.frag|0745e14409fc8678d26cddcda3422ba241313a449517e5760a82b9532cec7785"
  "LUT_3D_LiteWithMask.frag|caf07c5ee96505b7a54ab0077a7566c1fe51eccc821b5e0c1a098432943779e4"
  "LUT_3D_LiteWithTwoMask.frag|5107e417b5236b783a0ba2844badfad602826542a96333cd1eb401a51efb8c30"
  "LUT_RGBCurves.frag|067effdcaa3bf3a8cd568e5f296bf5c867af230fd0c41975ca7ac8e753aca32c"
  "LUT_RGBCurvesWithMask.frag|8a28fd85381351e520fe30c3abe3e576394b33e25597e5094e173168f63fa575"
  "LUT_RGBCurvesWithTwoMask.frag|8dfed2cef12c1b3103fdcceb157f7d034f17d9414508f13b653ce9bdf863e6d6"
  "LUT_GrayCurve.frag|033db09535860de314dc53f8c819fcca60dbbd70a213100e880dfe7405bc5d70"
  "LUT_GrayCurveWithMask.frag|3a7fc305e9497d16df7f640b4d28e4413aef18729a844e1fa400560dca2232a1"
  "LUT_GrayCurveWithTwoMask.frag|6f7e3dbde521201a79cadbd3c0deecf14473975553110c5890b6b25993708185")
  string(REPLACE "|" ";" _lut_source_pair "${_lut_source_pin}")
  list(GET _lut_source_pair 0 _lut_source_name)
  list(GET _lut_source_pair 1 _lut_source_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_lut_source_name}")
  file(SHA256 "${_assets}/${_lut_source_name}" _lut_source_actual)
  if(NOT _lut_source_actual STREQUAL _lut_source_expected)
    message(FATAL_ERROR "Original ${_lut_source_name} shader bytes changed")
  endif()
endforeach()
foreach(_lut_component lut_atlas lut_curves)
  add_executable(pm_${_lut_component}_contract ../${_lut_component}_contract.cpp)
  target_link_libraries(pm_${_lut_component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${_lut_component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${_lut_component}_${backend}_contract COMMAND pm_${_lut_component}_contract --backend ${backend})
  endforeach()
endforeach()

# Authenticated provided-coordinate/map consumer sources; no upstream model binding.
foreach(_uv_source_pin
  "Warp.frag|15a0200a1c5da224ecd29dded9ff3aa047853b1115f2cad9aa527cdbc52dd00f"
  "WarpAffine.frag|3392926134adcdc8dd4746ec25b8d4fcf6b758ed46123ff1b98ffccdabca4d78"
  "WarpAffineIncremental.frag|e36517a4de804148fbcad611ccd1fe3bc46cfe426c930e1c1d8f622a45a87111"
  "UVDeltaMap.frag|f228260fa6028250a903e8a6934b68af339b80ca8279cd33e4f9da1cb1090183"
  "UVMapWarp.frag|3041d7c89fcd8fce24deedb3036205fc4518daf30183c2bc739633f203339977"
  "FacialRefine_NormalFuseOffset.frag|e182419b47fcd36da08eb1ee1cf5c95b35cc2fa4737a1ef599a3c6d92cf22b02"
  "FacialRefine_V2FuseOffset.frag|37d63f5875d9860a9570368ac51a3216ecaa2f1d0ac9c1488f8bb76edb43b1e7"
  "FacialRefine_V2FuseEyeOffset.frag|eb904f48d9072a51a6173edf51e706f90fa2aee960407ef0f4ba1bc337e87260"
  "FacialRefine_NormalWarp.frag|54ea55ad251f77e378caabbed5fbc79d44d68ff70a85ec3b4ce525562798b29c"
  "FacialRefine_V2Warp.frag|75e47695d1080cb5c1a083b7e5ffae019912be11baa0628b2d71791f9068d0da"
  "GlobalStretch.frag|067d0f669d9e739febdb68f19c9fbda60ed504b2d68a0ed1c766d1f1fabcb44a"
  "AIBodyReshape.frag|0d2ce2042e8333f1c6045b8cb2c3c3e123bcfbc7dde830041f813c0a2235ba16"
  "PerspectiveTransform.frag|935e5bd8ee3aea89a01bc4ddb8424b3dbb5b6a87d1918b71d211a3f2a82d7206"
  "FaceWarp3D.frag|c944cc9d3fa203fab14eda8a4a4539328fd71ae89ea85f87a314e8713ec7f11e"
  "ReshapeNormal.frag|24c5ff3dce74a40391d80a3f8b2f0db7edc19011df81906fb59de214d99b17f0"
  "ReshapeNormalAdjClampEdge.frag|6874e5f6fd58cefb393cabfc4d168783950a1335c56d725b5657ff52a305ea06")
  string(REPLACE "|" ";" _uv_source_pair "${_uv_source_pin}")
  list(GET _uv_source_pair 0 _uv_source_name)
  list(GET _uv_source_pair 1 _uv_source_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_uv_source_name}")
  file(SHA256 "${_assets}/${_uv_source_name}" _uv_source_actual)
  if(NOT _uv_source_actual STREQUAL _uv_source_expected)
    message(FATAL_ERROR "Original ${_uv_source_name} shader bytes changed")
  endif()
endforeach()
foreach(_uv_component uv_affine uv_fields uv_remap uv_stretch)
  add_executable(pm_${_uv_component}_contract ../${_uv_component}_contract.cpp)
  target_link_libraries(pm_${_uv_component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${_uv_component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${_uv_component}_${backend}_contract COMMAND pm_${_uv_component}_contract --backend ${backend})
  endforeach()
endforeach()

# Exact provided mask/material source bodies; caller macro/operator scope is explicit.
foreach(_mask_source_pin
  "Sticker.frag|01fec0a78af5aff6f6fa026d731eb1dd5e0c8c34725c5dbdd425faab31e6c160"
  "StickerWithMask.frag|e90db60e1491210fc4fe69ec08a296a1cb162c935960f4b48c1fad2fcafcc786"
  "StickerWithTwoMask.frag|487909a62f2bfac5690884248455ba4d1429c2a2edeb4980a307a4dce10462ca"
  "LayerCopyWithMask.frag|b917eb8ee9f10f3cc9001e9419aeb5cdc77a154bbc28c442dcf75d6dfabf6a2f"
  "LayerMaskBlur.frag|85009eae9d3d086f3af4cfde84400ac98a610875b043d30780f62bcdbe655767"
  "LayerMaskMinAlpha.frag|cd266806acc605bf23c562b7ae957ca6e5f75587ecb08bc4e1c9d1efdd18b62e"
  "MaskExpandShink9.frag|3ce9baeb627e71db8450dc040cb2aa275d9d3e86c445dfb794cf9479a2256375"
  "MaskOpacity.frag|33719236644e6d629e2e2ecb9c32d0d19984731df55fdef51a27158761f20a25"
  "MaskThreshold.frag|576643fb2d77cbdd13b315734d8229f60763a868fd8df6eac3719719d19c27e3"
  "HumanMaskRestore.frag|b72469fe46d7310ad529f8e98f93f389c322c784857a6387a16e280cbfd1de83"
  "IrisRedMask.frag|499e7323c3c2972ade94ee786050ae129d68744c7fe5a907c911a60e7d7b8ec6")
  string(REPLACE "|" ";" _mask_source_pair "${_mask_source_pin}")
  list(GET _mask_source_pair 0 _mask_source_name)
  list(GET _mask_source_pair 1 _mask_source_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_mask_source_name}")
  file(SHA256 "${_assets}/${_mask_source_name}" _mask_source_actual)
  if(NOT _mask_source_actual STREQUAL _mask_source_expected)
    message(FATAL_ERROR "Original ${_mask_source_name} shader bytes changed")
  endif()
endforeach()
add_executable(pm_mask_consumers_contract ../mask_consumers_contract.cpp)
target_link_libraries(pm_mask_consumers_contract PRIVATE Halide::Halide)
target_compile_options(pm_mask_consumers_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
foreach(backend cpu cuda opencl)
  add_test(NAME pm_mask_consumers_${backend}_contract COMMAND pm_mask_consumers_contract --backend ${backend})
endforeach()

# Six exact supplied high/low frequency and moisturizing fragment consumers.
foreach(_retouch_source_pin
  "RetouchHLFreqProcessSimple.frag|99e0aea2619d16c5a3d087228d435fb2b00b56017efea787def2e1c59fba64b5"
  "RetouchHLFreqProcessWithRoi.frag|ccc96f3e3143227a94a3ee179953e209c646626a45a40711be0744c5acde935a"
  "RetouchMoisturizingProcess.frag|1831a8c37e54a7ecad45abe89d8bb984dd97ec0571237d8631bacf41a4f1f0f8"
  "RetouchMoisturizingProcessWithMask.frag|0c7735a8bc8b84eecc2b09238d3ef815e2e86b5b89690ddaae7aa343345af3db"
  "RetouchMoisturizingProcessWithTwoMask.frag|58af7a0c8d579f1ca58222a4613202ddd576c3580f1ac74eda73f1a1078cdf3a"
  "RetouchMoisturizingWeightData.frag|33018dcc9c13c892dde4bc6da9a66632225822bcd0ffc6a8b8622db826a7692b")
  string(REPLACE "|" ";" _retouch_source_pair "${_retouch_source_pin}")
  list(GET _retouch_source_pair 0 _retouch_source_name)
  list(GET _retouch_source_pair 1 _retouch_source_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_retouch_source_name}")
  file(SHA256 "${_assets}/${_retouch_source_name}" _retouch_source_actual)
  if(NOT _retouch_source_actual STREQUAL _retouch_source_expected)
    message(FATAL_ERROR "Original ${_retouch_source_name} shader bytes changed")
  endif()
endforeach()
foreach(component hlfreq_consumers moisturizing_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend})
  endforeach()
endforeach()

# Twelve exact supplied Gaussian/neighborhood source bodies (SimpleGauss asset reused).
foreach(_neighborhood_source_pin
  "FixKernelWithMask1D.frag|38733da7b621ec040c6c86796acb7bb64504bd7be0a782a0e35c3c243d7c7e87"
  "Gauss1DBlur.frag|31d568e87dd676fa9c26563c72a9b2ce9c47e43ad517856468439fb26d0acb3e"
  "Gauss1DWithMask.frag|6514e7b1e945a7ffbc58c68639ccd2c79c52dda004144afe38215bdd2513f513"
  "GaussStepAndSigma.frag|70ea027524672e52d5d3c486a74ec528506cf92caa8195ad8a46f07622130426"
  "SimpleGauss.frag|3df0b37445f3acfb4977e84dcf865bb24ceadddaedffde06b3072eb428ea743f"
  "MeanBlur.frag|ee1e579d0419fa2379641a19af9891112b133fd93df4003b2fc7f93d9fff37a7"
  "MeanBox2x2.frag|e2a201514c2eb8690890a9b400b261ff60d0683a2fb6369e4390a1a078f30211"
  "MedianBlur3x3.frag|cb6b603e7e8507cceb7f0ca0bc8342580790623803d2ad9ddb69761d1fe08b8b"
  "Dilate.frag|4cd00c5717c61d03cecb866251b74de19b2a63c74904ae9cabd42b870861da91"
  "Erode.frag|9266fc6913f093a98add124decac0f3c6cf0e21e523054ddfe942fe5ed3f3a9b"
  "ErodeStackedChannel.frag|178d2e87b89b792a90864d78e1593d35da83ef2ee2e57275eedc0ce57eb8ef17"
  "1DGaussBlur.frag|a06e8030a4c00a9c75102b3ad0072e6205938d2f2438149dd31a2032f83431e0")
  string(REPLACE "|" ";" _neighborhood_source_pair "${_neighborhood_source_pin}")
  list(GET _neighborhood_source_pair 0 _neighborhood_source_name)
  list(GET _neighborhood_source_pair 1 _neighborhood_source_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_neighborhood_source_name}")
  file(SHA256 "${_assets}/${_neighborhood_source_name}" _neighborhood_source_actual)
  if(NOT _neighborhood_source_actual STREQUAL _neighborhood_source_expected)
    message(FATAL_ERROR "Original ${_neighborhood_source_name} shader bytes changed")
  endif()
endforeach()
foreach(component gauss_consumers neighborhood)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract --backend ${backend})
  endforeach()
endforeach()

# Six supplied fill/brush source consumers; Gaussian body reused without a new blur kernel.
foreach(_fill_source_pin
  "BackFill.frag|2f3a44d9a67864d6cd91f8c3a1fea66771ad1b57884e351a3904fa38c9d633d6"
  "CutOutWithMask.frag|01a68c33eb023d2ee934f06c04fb70a12a2748ac9f7b268bf7aee7a7ec7cc1a5"
  "LensWarp.frag|6509c1b9dd19a04dde355ab1355c8e1eeecae435c4b52e3468adb75893089933"
  "LiquifyWarp.frag|7eb04eebf387c38461080e5d217772b9985a4ea8d267e997ed8aad503390b382"
  "LiquifyRunWarp.frag|227bf96fd814b1192781fc0a6a50afaa572ad610477f91b68ce39f5ee4caa3ec"
  "MaskEmergence.frag|eb088dd826e4442eb145cf2bdf2544691a40a2900ac59d939f09bb08cc19ba6f")
  string(REPLACE "|" ";" _fill_source_pair "${_fill_source_pin}")
  list(GET _fill_source_pair 0 _fill_source_name)
  list(GET _fill_source_pair 1 _fill_source_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_fill_source_name}")
  file(SHA256 "${_assets}/${_fill_source_name}" _fill_source_actual)
  if(NOT _fill_source_actual STREQUAL _fill_source_expected)
    message(FATAL_ERROR "Original ${_fill_source_name} shader bytes changed")
  endif()
endforeach()
foreach(component fill_consumers fill_sampling run_warp_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Five complete supplied bright-eye fragment contexts; existing pupil math reused.
foreach(_bright_eye_consumer_source_pin
  "BrightEyeCurveNormal.frag|f80616fd96d545f4e1a47601c615ed2da130ec72fe9515ba8ad5c6299dee696d"
  "BrightEyeCurveNormalWithExtraMask.frag|abfce5376b9373033a3af328a1e32dde8239580b5602c344007fb6ca1461324e"
  "BrightEyeCurveWithPupil.frag|8c29283bd53c3d80513ad6ac3c55917aabc0e3d45eddbf458eaacc5a0d36a702"
  "BrightEyeCurveWithPupilAndExtraMask.frag|3bce6edf935b6144a7086156efc992bd54b37dc4e1b6a2fbe195ff235c946ca1"
  "BrightEyeCurveWithPupilSaturation.frag|19f0505b13efa944b6aa1320a724ac5699607d25f0cac0a1fa46ffe27cf358ba")
  string(REPLACE "|" ";" _bright_eye_consumer_pair "${_bright_eye_consumer_source_pin}")
  list(GET _bright_eye_consumer_pair 0 _bright_eye_consumer_name)
  list(GET _bright_eye_consumer_pair 1 _bright_eye_consumer_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_bright_eye_consumer_name}")
  file(SHA256 "${_assets}/${_bright_eye_consumer_name}" _bright_eye_consumer_actual)
  if(NOT _bright_eye_consumer_actual STREQUAL _bright_eye_consumer_expected)
    message(FATAL_ERROR "Original ${_bright_eye_consumer_name} shader bytes changed")
  endif()
endforeach()
foreach(component bright_eye_normal_consumers bright_eye_pupil_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Exact supplied body source consumer bodies; no input producer recovery.
foreach(_body_source_pin
  "BodyLiquid.frag|4325da574be4d5f1ce412209bbeec1e58e5dc71a9c7c603d32f69dde76fa7ee9"
  "BodyMultipleDegreeLiquid.frag|4360292adbf127573a097151a7b549a652d2ecd7277592a6aadc1905ce458721"
  "BodySelfRefreshLiquid.frag|0da2f171506ba1eb64198891c6547a841fa9b5842f8af366eb78ec43e5da8b73"
  "EnhanceBreast.frag|e8af851964b6e6d0f62650852356f926ad7124e1dc6a72d8436b32bea36ff573"
  "DegreeMask.frag|cf03aacf2e9e6448d0430ab31588c9104f58db890369ec95fd3443ea788b3830"
  "RefineShift.frag|045afc00386e4970285cb27da2cf6fd37caa2ba1dded9a3da3e38fe46368bf41")
  string(REPLACE "|" ";" _body_pair "${_body_source_pin}")
  list(GET _body_pair 0 _body_name)
  list(GET _body_pair 1 _body_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_body_name}")
  file(SHA256 "${_assets}/${_body_name}" _body_actual)
  if(NOT _body_actual STREQUAL _body_expected)
    message(FATAL_ERROR "Original ${_body_name} shader bytes changed")
  endif()
endforeach()
foreach(component body_point_consumers body_protection_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Exact supplied brush source consumer bodies; no input producer recovery.
foreach(_brush_source_pin
  "MaskTrace.frag|5f25edc1ca7ddd2688ba8967a09851f593cd65d94d880d23d6e4f99c3beb2871"
  "MaskTrace4ShadowRetain.frag|6c7684a1b51cfc4d2c422328d912465c7cdffc0b7a6a780c09a63bebb404fbed"
  "MaskTraceBlend.frag|c1dff821ba11b0831f65808addedd95bb9756c02437345759e35347176599b0c"
  "WaterMask.frag|27f9a5c6cef2cd6e3d9c28ab6c0348daa94d25c818fd50c8e35417776663fed8"
  "SmartSelectMask.frag|2a7c9e42b25a1f80bfba89684ccb29b9c510210e35dfff0b2d7eca71c8335708"
  "CheckMaxChannel.frag|fcda64c48a102d6ede4b6c6d5245acf6cfdd398b6fd592f75e31d4513f712e77"
  "ChannelTransfer.frag|fac5d6d99e9bfaa39f13fa7d7415e5149583f38f083113cd3d7e2f2c9e8af19a"
  "DiffTexture.frag|e5289cf227cfccef17cf7e5c131fb271a03204c784d6ae8dc111b854abf29bed")
  string(REPLACE "|" ";" _brush_pair "${_brush_source_pin}")
  list(GET _brush_pair 0 _brush_name)
  list(GET _brush_pair 1 _brush_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_brush_name}")
  file(SHA256 "${_assets}/${_brush_name}" _brush_actual)
  if(NOT _brush_actual STREQUAL _brush_expected)
    message(FATAL_ERROR "Original ${_brush_name} shader bytes changed")
  endif()
endforeach()
foreach(component brush_trace_consumers channel_mask_consumers diff_texture_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Exact supplied Paint brush-effect source consumer bodies; no producer or native binding.
foreach(_brush_effect_source_pin
  "BlendEffect.frag|876152577a46be05f219554dcc2d4fa587e79391509ce52c57f662318c1c07ba"
  "CloneStampBlendEffect.frag|44d74e32823c12b22fcd669d83c10d0ab533593a90c9235a00f3bee0ad13afc1"
  "SymmetricBlendEffect.frag|1b5ba4209ca2ced526f1efd22f8ec6fbbdf025fd98c53303bafbd02ec37ea2ff"
  "MaskBlendToEffect.frag|52e8b4682a8bb0052818a1683d8bff724ae9f2cceb03b93c8eb1a114dfdac8e1"
  )
  string(REPLACE "|" ";" _brush_effect_pair "${_brush_effect_source_pin}")
  list(GET _brush_effect_pair 0 _brush_effect_name)
  list(GET _brush_effect_pair 1 _brush_effect_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_brush_effect_name}")
  file(SHA256 "${_assets}/${_brush_effect_name}" _brush_effect_actual)
  if(NOT _brush_effect_actual STREQUAL _brush_effect_expected)
    message(FATAL_ERROR "Original ${_brush_effect_name} shader bytes changed")
  endif()
endforeach()
foreach(component blend_effect_consumers mask_blend_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()
target_include_directories(pm_run_warp_consumers_contract PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../generator")

# Two supplied frame/tint source consumers; no producer or native binding.
foreach(_frame_source_pin
  "FrameColorize.frag|6e195882aea6d8ab394272398edcdb6d7c5414652de04ebccd8217fcbebf5496"
  "FrameDominantColor.frag|151bc8b08938239c2319042a28edfaf9ba17fd529d610f60ad7711d5b198bc91")
  string(REPLACE "|" ";" _frame_pair "${_frame_source_pin}")
  list(GET _frame_pair 0 _frame_name)
  list(GET _frame_pair 1 _frame_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_frame_name}")
  file(SHA256 "${_assets}/${_frame_name}" _frame_actual)
  if(NOT _frame_actual STREQUAL _frame_expected)
    message(FATAL_ERROR "Original ${_frame_name} shader bytes changed")
  endif()
endforeach()
foreach(component frame_colorize_consumers frame_dominant_color_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Three supplied dispersion/fade source consumers; provided sampler/uniform inputs only.
foreach(_dispersion_source_pin
  "ColorDispersion.frag|a5b3bb1c2df5907d6f807a823068e55494faed9a4a5919d07c4f302b7d80d151"
  "ColorDispersionRGB.frag|c8073923c0816966cf6866be92c6e121ce70012e6fe3a55a6ba3f9e1954c49f0"
  "Fade.frag|cc1be2217346484a7f81cb5eaccdd4a4f97eb222423e41982246dc09071d50e9")
  string(REPLACE "|" ";" _disp_pair "${_dispersion_source_pin}")
  list(GET _disp_pair 0 _disp_name)
  list(GET _disp_pair 1 _disp_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_disp_name}")
  file(SHA256 "${_assets}/${_disp_name}" _disp_actual)
  if(NOT _disp_actual STREQUAL _disp_expected)
    message(FATAL_ERROR "Original ${_disp_name} shader bytes changed")
  endif()
endforeach()
foreach(component color_dispersion_consumers fade_consumer)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Four supplied glow/light source consumers; provided sampler/uniform inputs only.
foreach(_glow_source_pin
  "Glow_Exposure.frag|406f533b2c77d0324438fa42818873514a8c2a4b6ba5c2a18c1786334e3a0000"
  "Glow_LayerMerge.frag|fb59c8ff7e3075b7bfd053a9840062ee0649d7e6bba40bc364df3fcc88d0b3e2"
  "Glow_OffsetBlur.frag|3a8c445dd8982834bf2c22ab19dddf95dfee543eaea7649431f4a7fed4407bd1"
  "GlowOverlay.frag|8c550ef42674d82122c75f4a18421297aaf8074fc018ffb470a6b906c5ab990d")
  string(REPLACE "|" ";" _glow_pair "${_glow_source_pin}")
  list(GET _glow_pair 0 _glow_name)
  list(GET _glow_pair 1 _glow_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_glow_name}")
  file(SHA256 "${_assets}/${_glow_name}" _glow_actual)
  if(NOT _glow_actual STREQUAL _glow_expected)
    message(FATAL_ERROR "Original ${_glow_name} shader bytes changed")
  endif()
endforeach()
foreach(component glow_consumers glow_overlay_consumer)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Five supplied paint color/preview source consumers; provided sampler/uniform inputs only.
foreach(_paint_prev_pin
  "CustomizeWaterMark.frag|83597a334c8d6e270cc37771263bde1d9bc05ebb65a98624bc0902dbf50c5060"
  "IDPhotoTypesetting.frag|4667f3cb2d144f364e57bbb123e019a293481262d9d91f077d1447a05bb7fa6d"
  "InvertColor.frag|94ea8e6fe879b9380d20c0838be708664550f423191d291ae6ec27078b5797a5"
  "MaskGeometryPreview.frag|0bd656c9139dc5cb3301b269a385db0a282fb2df1a7b6dc2eee9d7d47f168974"
  "PatchPreview.frag|175882004d897af52e7d69d1197f498b602f0a07e1353fb090d3351669e8a9b0")
  string(REPLACE "|" ";" _paint_prev_pair "${_paint_prev_pin}")
  list(GET _paint_prev_pair 0 _paint_prev_name)
  list(GET _paint_prev_pair 1 _paint_prev_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_paint_prev_name}")
  file(SHA256 "${_assets}/${_paint_prev_name}" _paint_prev_actual)
  if(NOT _paint_prev_actual STREQUAL _paint_prev_expected)
    message(FATAL_ERROR "Original ${_paint_prev_name} shader bytes changed")
  endif()
endforeach()
foreach(component paint_color_consumers paint_preview_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied paint-channel, sharpness, light-threshold and LBS-blend source consumers; provided sampler/uniform inputs only.
foreach(_batch126_pin
  "LBS_Blend.frag|7514f278d7571639abf05e3c0e6724a62c8a5b0f7bdd39c683696623fbfd8a4c"
  "LumaToAlpha.frag|9ddd584d31447036ee0b4e162ab9a155050aff2157efbcedea3a562744b5ef8a"
  "PaintBase.frag|99b6bf1f49078e025a70314ed5556ab118f56f124d1bf04e7edafb904e01ffb8"
  "PatchCopy.frag|849071b80d0e77097339679dbb4a46f5889b58777d651558ab1164d78f61464e"
  "Sharpness.frag|298ab3b69a5b8e297348cc09c398c7af19e001e5ec490789e3d15961820925c8"
  "SingleChannel.frag|cb760f3a8e63622a3663d72f8412774a10a6ef82e61a50cc9efd7a9320391564"
  "SmoothSingleChannel.frag|9b3184b189aa558919f4b529e96278c6916f3ce4e688ccee21e1945f8bad1e1d"
  "Threshold.frag|13e57368f1f1dd2f96fd3b51ebfd132bc03058b02646aba8b65abe13f7d3b579")
  string(REPLACE "|" ";" _batch126_pair "${_batch126_pin}")
  list(GET _batch126_pair 0 _batch126_name)
  list(GET _batch126_pair 1 _batch126_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch126_name}")
  file(SHA256 "${_assets}/${_batch126_name}" _batch126_actual)
  if(NOT _batch126_actual STREQUAL _batch126_expected)
    message(FATAL_ERROR "Original ${_batch126_name} shader bytes changed")
  endif()
endforeach()
foreach(component paint_channel_consumers sharpness_threshold_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Nine supplied lensblur-mask, paintfx, ID-photo-line and utility source consumers; provided sampler/uniform inputs only.
foreach(_batch127_pin
  "BrushStamp.frag|21651c380a44b1e3922e9e98181267a3d4b64a4216d94331ce5f6eab1e8d4578"
  "Color.frag|429a3b48d435ac39d505a74d7870201a3aa52176dfa1045e327b680af8aa2a62"
  "IDPhotoTypesettingLine.frag|0378ca4471fd58cc56b96282807c503d349da4915573b2f596e847b8eda60d7c"
  "LB_BlendWidthDepth.frag|2a5dbad64ae02447b485ef2c5f9c918837aa5e93bd33c7a649e821779d1d37e7"
  "LB_ShowMask.frag|2218684bac74ad92b3dc77e36d996ae56e5ecf01a7bc52ba25ca32384afaed56"
  "LB_UpdateRadius.frag|45ee7862c2ce3698f2d302f226db518f1145b2457cdf048969521948d4d44225"
  "MultiLabel.frag|3231becd4b0e1fc17ace3d40ae13cca657c4d052fcc80f8029237278881458b7"
  "Point.frag|79eec8ba4f4aab963660c1377decf021de2c362d923ea615b0bfe4f0a04ba0de"
  "StructureTensor.frag|5f3e51dd4426b82fe75a9c8b4dc6e6cda8913af47a69d49f80965d6051e83480")
  string(REPLACE "|" ";" _batch127_pair "${_batch127_pin}")
  list(GET _batch127_pair 0 _batch127_name)
  list(GET _batch127_pair 1 _batch127_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch127_name}")
  file(SHA256 "${_assets}/${_batch127_name}" _batch127_actual)
  if(NOT _batch127_actual STREQUAL _batch127_expected)
    message(FATAL_ERROR "Original ${_batch127_name} shader bytes changed")
  endif()
endforeach()
foreach(component lensblur_mask_consumers paintfx_idphoto_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied KIRA, Basic, Fisheye, FisheyeReverse, RowShift, GlitchBlockDisplace, Pixelated and MoveAndBlur source consumers; provided sampler/uniform inputs only.
foreach(_batch128_pin
  "Basic.frag|3d0f451d3d6b08242316e8c680f3157dd2d3632693a4c059a0fa2db742d31dc2"
  "Fisheye.frag|eaffaa45c97f7db5630060fe068b01afe3473e1eaf33237829893b520150dd88"
  "FisheyeReverse.frag|31e3d39ec41b8aed80faf4c7b9dc4e601d38fb6b2b49df2025460ebcacb6c397"
  "GlitchBlockDisplace.frag|9e0373ad128d79da7cfd3a6cf04d88baebc7047ede65995a99a2b6d7a720d0d1"
  "KIRAAlphaBoxDownsample.frag|f4dbc9f839ae0b1bf6d144927e77963b9aae98912a8e9b3fd71013ba5da1d3de"
  "MoveAndBlur.frag|25a4a52238d702e32df1cb57fb74bcc4ddc8a4cd79ac5434e74f094c31b5e3c0"
  "Pixelated.frag|98372585c7194599abea88aa3f4edfa950171fcb8946c3b12bcba959c2a2f9b1"
  "RowShift.frag|1f95eeb2e51decab72f138610f7ffe5ef211f417b614b32a4e45a19c009070ea")
  string(REPLACE "|" ";" _batch128_pair "${_batch128_pin}")
  list(GET _batch128_pair 0 _batch128_name)
  list(GET _batch128_pair 1 _batch128_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch128_name}")
  file(SHA256 "${_assets}/${_batch128_name}" _batch128_actual)
  if(NOT _batch128_actual STREQUAL _batch128_expected)
    message(FATAL_ERROR "Original ${_batch128_name} shader bytes changed")
  endif()
endforeach()
foreach(component kira_fisheye_consumers special_effect_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied LensBlur bokeh/gamma and Light/Glow threshold/range source consumers; provided sampler/uniform inputs only.
foreach(_batch129_pin
  "Glow_OutherGlow.frag|546f0ec5ddf87d6435c0ee8aca8a7266b6a28c423f9afecfcb18db7cee37f957"
  "Glow_ShowRange.frag|3404ac1b23336c84060405cc18c67fcdef1acb160d45c07d3c7019810651c183"
  "LBS_Gamma.frag|551cfef70f75429a179a8fccae11c77364ea6f15735c7948957c7dc75cb734f0"
  "LBS_NormalizeAndGammaInv.frag|de727baaef4e1b9b7165e508433de84b496f9cdacc1e6b3ad27b45f7d6ee771f"
  "LB_BoxBlur.frag|14f0e2cf74ff758985bfaede1f9f53ec37a4e7f755fa7c3cd92b4df716d156ff"
  "LB_ShowBokeh0.frag|5ada8d33a0c461149eaa6a6a53da73df4d784c02b4bec996f31a67e82131877c"
  "LB_ShowBokeh2.frag|c150435902f0ca24fead9a0000e90b87689a929e060a494528487e2518699e78"
  "ThresholdRGBGamma.frag|d98c4d07b12a5afc13ea80ea55ab714a28e8b4671bbbe99a78087c423da9b66b")
  string(REPLACE "|" ";" _batch129_pair "${_batch129_pin}")
  list(GET _batch129_pair 0 _batch129_name)
  list(GET _batch129_pair 1 _batch129_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch129_name}")
  file(SHA256 "${_assets}/${_batch129_name}" _batch129_actual)
  if(NOT _batch129_actual STREQUAL _batch129_expected)
    message(FATAL_ERROR "Original ${_batch129_name} shader bytes changed")
  endif()
endforeach()
foreach(component lensblur_bokeh_consumers glow_threshold_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied Glow blur/gamma/radial and Fisheye/Smear/MotionBlur source consumers; provided sampler/uniform inputs only.
foreach(_batch130_pin
  "BackgroundSmear.frag|2d3036abfcbc4ba0ce6c7109d3853414b2d0dda6219b832706cfd055a3751d47"
  "Glow_BlurSigma.frag|d379365bd30e80a3d552cf2d45830fae29b2366f386a51b4193545032dde56be"
  "Glow_Gamma.frag|e144825c12043ed061246463883c8dcebb11e05352e003ab4a76cadc2ec956aa"
  "Glow_GammaInv.frag|63c11eb8ba9ecbfe5e40910245ee57ef6d4bffe165cba7faff5cd372142a167d"
  "Glow_RadialBlur.frag|14171a1c9d8e808e4d0b17560c8c48fb0cb4e56a1865cc880114b91a88967671"
  "LensRimShading.frag|7eaa126757cbf73a2f2d107497f17a39d6629eac97ac152ede3144ca94e9f2d8"
  "MotionBlur.frag|c753a2d266e4d32e364dee0c3aef41bd134cdb003b8954576f80d7a2ee2c2813"
  "SphericalAberration.frag|e6ebc47cc5c30e61aaae24a25f74de538f00d9a6c527df9b044b038f7c75ec08")
  string(REPLACE "|" ";" _batch130_pair "${_batch130_pin}")
  list(GET _batch130_pair 0 _batch130_name)
  list(GET _batch130_pair 1 _batch130_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch130_name}")
  file(SHA256 "${_assets}/${_batch130_name}" _batch130_actual)
  if(NOT _batch130_actual STREQUAL _batch130_expected)
    message(FATAL_ERROR "Original ${_batch130_name} shader bytes changed")
  endif()
endforeach()
foreach(component glow_blur_consumers fisheye_smear_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied PaintFX/LensBlur/Desharpen, LB_LF_Noise/MaxRadius/LayerSum and CircleDispersion source consumers; provided sampler/uniform inputs only.
foreach(_batch132_pin
  "CircleDispersion.frag|bf57ba9cb1227272ae3e4f03c9990c11cdbc564df6f4faabfdc775aef3441743"
  "Desharpen.frag|1220351436a1b6fdcf6c88e591a7c1eef1ab343d79bb47974300bd02ed45f08a"
  "LB_HumanParsingMaskBox.frag|88ce2baa686f76819451ff8bdee26046f70e2eb31c5f1cf64d66d94775f90079"
  "LB_LF_Noise.frag|e113abc7db42813dc7fc7aee5e46088d58a6085dfd3a240023401ea36e406131"
  "LB_LayerSum.frag|331275e4a895cba59b21752c1752bc419e2f1c6ac3b840fd112f0c7c8ab09760"
  "LB_MaxRadius.frag|e62bdd9d35df7996c35c5b03768178ac80cb48e799ae7ab11cfb57798106f6a3"
  "TensorGaussian.frag|d3d0ff0553cf564a68c35a990c82eceefba6be1fdfb079d05378e9b85df234c6"
  "USM.frag|a1ee44b55f8773e6385c0a6624b9732d66f6a5df46ed0e712d134aa5f12c5ed6")
  string(REPLACE "|" ";" _batch132_pair "${_batch132_pin}")
  list(GET _batch132_pair 0 _batch132_name)
  list(GET _batch132_pair 1 _batch132_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch132_name}")
  file(SHA256 "${_assets}/${_batch132_name}" _batch132_actual)
  if(NOT _batch132_actual STREQUAL _batch132_expected)
    message(FATAL_ERROR "Original ${_batch132_name} shader bytes changed")
  endif()
endforeach()
foreach(component paintfx_lensblur_consumers lensblur_noise_dispersion_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Six clean supplied RealGrain noise, RadialBlur, RotateBlur and CheckerboardGrid source consumers (GlitchBlockMask quarantined in GLITCH_BLOCK_MASK_FRONTIER.json); provided sampler/uniform inputs only.
foreach(_batch131_pin
  "CheckerboardGrid.frag|da814445be3c01ca05347c8aaa5876b0d873f5fd38b83cc4fea6de0f9c622d04"
  "NoiseBlend.frag|e5488f0cdecb79a4e11364218ffb3e38aa0d4f0f997f70889c11983eca210206"
  "NoiseCopy.frag|9621cd18ef4bad629c2c6e0bb350caeafc1e36aa4798bd698a5dc4687f9b0bdf"
  "NoiseMerge.frag|152fccba4815cd47949f1176f5d3a66cb8462b877cb504a9d8a1e7f2b8bb178a"
  "RadialBlur.frag|ea14dcfefcf33e85232d0dc4b15a355594cc0c0ce367ec9ea02c198ad31214f0"
  "RotateBlur.frag|c8dd28e8c3a35e94c7cb9edce66a5e90e4a57018bde4f68bb093293ece7e0ef9")
  string(REPLACE "|" ";" _batch131_pair "${_batch131_pin}")
  list(GET _batch131_pair 0 _batch131_name)
  list(GET _batch131_pair 1 _batch131_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch131_name}")
  file(SHA256 "${_assets}/${_batch131_name}" _batch131_actual)
  if(NOT _batch131_actual STREQUAL _batch131_expected)
    message(FATAL_ERROR "Original ${_batch131_name} shader bytes changed")
  endif()
endforeach()
foreach(component realgrain_noise_consumers radial_rotate_blur_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied PostCropVignetting, CircularBlur, MultiDirectionalGlow, BgShadowAnchor, AILensBlurMap, SmartSelectBrushPreview, MaskGeometry and MaskGeometryV2 source consumers; provided sampler/uniform inputs only.
foreach(_batch133_pin
  "AILensBlurMap.frag|ca2e6a6b652cb302e5af4e5a8c895edcc17070a64b00b601719a677c97c5092e"
  "BgShadowAnchor.frag|66fde8ddb9be653a08bcb0af7354d84d3ac46d92ce08bfe2dfe34e1b77aa2a3d"
  "CircularBlur.frag|3cec1b616798c2e0af027339474c27d7ed7bcf7d04cf3ef47ce89fea4f8c5a58"
  "MaskGeometry.frag|f4836ed53a65435901c9a3a78d62ed59f886ba92d281a54ff1e7b7b2bafb1b29"
  "MaskGeometryV2.frag|dc66d4392938012080163a1a5098f2c4f70f3aca0d0e63cbaadefb53d207351c"
  "MultiDirectionalGlow.frag|18a6d4bb7ab16595250a0110d310c78349b1bf88611d3b073a3e6dd0ac45106a"
  "PostCropVignetting.frag|2cdc95bcac3aac41ff8f1075cc23d8fb46835565c7613ea086a588c13fdcab24"
  "SmartSelectBrushPreview.frag|1f57be1895b6f5e9896c25d1b25f6ddaa5d9ab3fe5b10c6bbb5950d195b39c99")
  string(REPLACE "|" ";" _batch133_pair "${_batch133_pin}")
  list(GET _batch133_pair 0 _batch133_name)
  list(GET _batch133_pair 1 _batch133_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch133_name}")
  file(SHA256 "${_assets}/${_batch133_name}" _batch133_actual)
  if(NOT _batch133_actual STREQUAL _batch133_expected)
    message(FATAL_ERROR "Original ${_batch133_name} shader bytes changed")
  endif()
endforeach()
foreach(component effect_vignette_glow_consumers paint_mask_geometry_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Seven clean supplied HSLTuner, TempTint, Glow_Fuse, BgReflectionMix, SingleLabel, MultiColor and BasicTextureMapping source consumers; provided sampler/uniform inputs only (BgShadowRetainPostProcess.frag quarantined in BG_SHADOW_RETAIN_FRONTIER.json).
foreach(_batch134_pin
  "BasicTextureMapping.frag|15a0200a1c5da224ecd29dded9ff3aa047853b1115f2cad9aa527cdbc52dd00f"
  "BgReflectionMix.frag|fa47f58e70e5dce698d80eb0806342643cfbb251bfac265baf4c813ecb9be259"
  "Glow_Fuse.frag|4e3b2fe62e0ee80c3131a1e3d492308623e9a80219492ed1e8e7b33aa2184a34"
  "HSLTuner.frag|c48d82af9f45ab0eb8914bdf9d12e5a39b85f5bd7d343196547f8f0f3b02b080"
  "MultiColor.frag|3231becd4b0e1fc17ace3d40ae13cca657c4d052fcc80f8029237278881458b7"
  "SingleLabel.frag|429a3b48d435ac39d505a74d7870201a3aa52176dfa1045e327b680af8aa2a62"
  "TempTint.frag|08dcc015205d02ec5623c0a941fd8ca02d9be4ecafef07a1b6622906681364a4")
  string(REPLACE "|" ";" _batch134_pair "${_batch134_pin}")
  list(GET _batch134_pair 0 _batch134_name)
  list(GET _batch134_pair 1 _batch134_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch134_name}")
  file(SHA256 "${_assets}/${_batch134_name}" _batch134_actual)
  if(NOT _batch134_actual STREQUAL _batch134_expected)
    message(FATAL_ERROR "Original ${_batch134_name} shader bytes changed")
  endif()
endforeach()
foreach(component hsl_tint_consumers label_overlay_post_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied LB_Fuse, LB_Gamma, LB_GammaInv, LB_SrcGamma, LB_Portrait, LB_ShowBokeh1, KuwaharaGeneralized and KuwaharaAnisotropic source consumers; provided sampler/uniform inputs only (LB_Portrait GLSL 130 textureLod/smoothstep recorded as EXPECTED_RAW_REJECTION in GL 2.1).
foreach(_batch135_pin
  "KuwaharaAnisotropic.frag|f8b9aaada9c61445d260bcb3218eea97f1aab4e82f64bbdf4cf35214e8f82a2a"
  "KuwaharaGeneralized.frag|b54285f36c4acb37efee40bd6d55aed9a529101a4bb99b5087cafed711f145bf"
  "LB_Fuse.frag|0f7bae1f3d03a0577ac6c17657d77fce11f835b8711bb339e9c1de98505b0cca"
  "LB_Gamma.frag|7de3944e775f64a5a32394b326b4cb166d70311c514191894f2c7fa49c2890ea"
  "LB_GammaInv.frag|60c29b4defe9560904f84a69cceab85c0563199626b423a37858186dce8c7c6a"
  "LB_Portrait.frag|fad98c1ad65f4b5a8e2b7a83db67130bdbb4c25690e0fde5beda90a8c9ccfebc"
  "LB_ShowBokeh1.frag|528f42d5570db2277e12a5bb30db6d65f0648ddc0a2e99186895bf544a0b7086"
  "LB_SrcGamma.frag|383aa6c7d7a14b9a210a35a0d9255ee8004d5278d1e8f060f996bc7405ab4d10")
  string(REPLACE "|" ";" _batch135_pair "${_batch135_pin}")
  list(GET _batch135_pair 0 _batch135_name)
  list(GET _batch135_pair 1 _batch135_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch135_name}")
  file(SHA256 "${_assets}/${_batch135_name}" _batch135_actual)
  if(NOT _batch135_actual STREQUAL _batch135_expected)
    message(FATAL_ERROR "Original ${_batch135_name} shader bytes changed")
  endif()
endforeach()
foreach(component lensblur_gamma_fuse_consumers lensblur_portrait_kuwahara_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Eight supplied KIRA, KIRATextureBased, KIRAWithMask, KIRATextureBasedWithMask, LB_Gather, LB_PyGather, LB_Py_Process and LB_Visualise source consumers; provided sampler/uniform inputs only (30 raw GL 2.1 rejections on KIRA* LINEAR_BURN BlendSubstract and LB_Gather/LB_PyGather/LB_Py_Process GLSL 130/int-smoothstep/float-suffix recorded as EXPECTED_RAW_REJECTION).
foreach(_batch136_pin
  "KIRA.frag|8f1dfb27f8af9bf2cc8de883552586efad7fc409a1b0beaeac1613ab45e1a0d6"
  "KIRATextureBased.frag|ab246144b791997db74c45a6794135e846e361961d596cedfe3e0b24e40c898a"
  "KIRATextureBasedWithMask.frag|8a3b1e7663ce017e27b4616dbfa1074016b5e905962d7b8781f39af77f0c0f61"
  "KIRAWithMask.frag|7e92d95d3f047447fa0e087abb70d34b06db5a7a4b68358cf17c3b89cb5740a2"
  "LB_Gather.frag|98f6b78864aaba0c03da2392fd03ff0c97a6829d9f8e42d77ba0662c6c46daf6"
  "LB_PyGather.frag|f314354a422b823d7906504b4a78e89d0303d6d6dcab5e003cb9330e2a25bd14"
  "LB_Py_Process.frag|c8b5f5355090b53b44429d63897d38b87887b180a002f2e7174ced6a12c30a77"
  "LB_Visualise.frag|451cbbf9f764e5615b6d1d2dfc8b816d9384d22864a2670430350fae03466192")
  string(REPLACE "|" ";" _batch136_pair "${_batch136_pin}")
  list(GET _batch136_pair 0 _batch136_name)
  list(GET _batch136_pair 1 _batch136_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch136_name}")
  file(SHA256 "${_assets}/${_batch136_name}" _batch136_actual)
  if(NOT _batch136_actual STREQUAL _batch136_expected)
    message(FATAL_ERROR "Original ${_batch136_name} shader bytes changed")
  endif()
endforeach()
foreach(component kira_composite_consumers lensblur_gather_process_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()

# Nine non-PRNG supplied ASCIIArt, ASCIILab, ASCIILabSubject, BgReflection, EdgeStriations, GlowBlendRibbon, LB_PyMask, LB_PySum and LB_UpSampleBlend source consumers; provided sampler/uniform inputs only (4 raw GL 2.1 rejections on LB_PySum vec4*vec2 recorded as EXPECTED_RAW_REJECTION; Glow_ScreenBlendOrgColor sealed in GLOW_SCREEN_BLEND_ORG_COLOR_FRONTIER.json).
foreach(_batch137_pin
  "ASCIIArt.frag|484a23370f979f9e7eb09139d1386452a733d4dc321e0a01d5f956f28085aea5"
  "ASCIILab.frag|1af5378a1d7e68fb2a03d57bbab2a42ab6ee5d3cd67d3505c9bd6999e6a2af7c"
  "ASCIILabSubject.frag|d1cb2af86b1637e8f0493bc6c85a9cba12b2497da032ac604d58b272dd799bf6"
  "BgReflection.frag|4fdfe03203c55447355d258b126ae0eafed506882a88153c0e26142c8ab7a3b1"
  "EdgeStriations.frag|be0eb618425143a13c2895d395f07be865c6f3f81f72a85d0d0f435609a45d9d"
  "GlowBlendRibbon.frag|980929be673fb647a081d2a8696b6781567b58e99dc4f0ba7bc1a5fd85adefe6"
  "LB_PyMask.frag|ac4f310f452bdc1e56ecd3d626d172d2db4afaeab811623923cecaafdf1bb216"
  "LB_PySum.frag|40237b7fca4a05371871117bee565d6aa03a0ba11360dbd2d967210551ddbac0"
  "LB_UpSampleBlend.frag|53a350645a43583fda026483b3400f471835c0ae91ba12a4a501c800439e7d0b")
  string(REPLACE "|" ";" _batch137_pair "${_batch137_pin}")
  list(GET _batch137_pair 0 _batch137_name)
  list(GET _batch137_pair 1 _batch137_expected)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_assets}/${_batch137_name}")
  file(SHA256 "${_assets}/${_batch137_name}" _batch137_actual)
  if(NOT _batch137_actual STREQUAL _batch137_expected)
    message(FATAL_ERROR "Original ${_batch137_name} shader bytes changed")
  endif()
endforeach()
foreach(component ascii_edge_glow_consumers lensblur_py_blend_consumers)
  add_executable(pm_${component}_contract ../${component}_contract.cpp)
  target_link_libraries(pm_${component}_contract PRIVATE Halide::Halide)
  target_compile_options(pm_${component}_contract PRIVATE -O2 -ffp-contract=off -fno-fast-math)
  foreach(backend cpu cuda opencl)
    add_test(NAME pm_${component}_${backend}_contract COMMAND pm_${component}_contract ${backend} "${CMAKE_CURRENT_BINARY_DIR}/exports/${component}/${backend}")
  endforeach()
endforeach()
