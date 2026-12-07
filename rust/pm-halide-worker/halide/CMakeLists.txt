cmake_minimum_required(VERSION 3.28)
project(pixelmaster_halide_u5 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(PM_HALIDE_BACKEND "cuda" CACHE STRING "PixelMaster Halide backend")
set_property(CACHE PM_HALIDE_BACKEND PROPERTY STRINGS cuda opencl metal cpu)

if(PM_HALIDE_BACKEND STREQUAL "cuda")
  set(_pm_default_target "host-cuda-cuda_capability_86")
elseif(PM_HALIDE_BACKEND STREQUAL "opencl")
  set(_pm_default_target "host-opencl")
elseif(PM_HALIDE_BACKEND STREQUAL "metal")
  if(APPLE AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    set(_pm_default_target "x86-64-osx-sse41-metal")
  else()
    set(_pm_default_target "arm-64-osx-metal")
  endif()
elseif(PM_HALIDE_BACKEND STREQUAL "cpu")
  if(APPLE)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
      set(_pm_default_target "arm-64-osx")
    else()
      set(_pm_default_target "x86-64-osx-sse41")
    endif()
  elseif(WIN32)
    set(_pm_default_target "x86-64-windows-sse41")
  else()
    set(_pm_default_target "x86-64-linux-sse41")
  endif()
else()
  message(FATAL_ERROR "Unsupported PixelMaster Halide backend: ${PM_HALIDE_BACKEND}")
endif()
set(PM_HALIDE_TARGET "${_pm_default_target}" CACHE STRING "Pinned Halide target")
set(_pm_target_valid FALSE)
if(PM_HALIDE_TARGET STREQUAL _pm_default_target)
  set(_pm_target_valid TRUE)
elseif(PM_HALIDE_BACKEND STREQUAL "metal" AND
       (PM_HALIDE_TARGET STREQUAL "arm-64-osx-metal" OR PM_HALIDE_TARGET STREQUAL "x86-64-osx-sse41-metal"))
  set(_pm_target_valid TRUE)
elseif(PM_HALIDE_BACKEND STREQUAL "cuda" AND
       (PM_HALIDE_TARGET STREQUAL "x86-64-windows-cuda-cuda_capability_86" OR PM_HALIDE_TARGET STREQUAL "x86-64-linux-cuda-cuda_capability_86"))
  set(_pm_target_valid TRUE)
endif()
if(NOT _pm_target_valid)
  message(FATAL_ERROR
    "PixelMaster ${PM_HALIDE_BACKEND} backend requires ${_pm_default_target}, got ${PM_HALIDE_TARGET}")
endif()
if(MSVC)
  set(PM_WARN_FLAGS /W3 /bigobj /utf-8)
  add_compile_options(/bigobj /utf-8)
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
else()
  set(PM_WARN_FLAGS -Wall -Wextra -Wpedantic)
endif()
if(PM_HALIDE_BACKEND STREQUAL "cuda")
  add_compile_definitions(PM_HALIDE_BACKEND_CUDA=1)
elseif(PM_HALIDE_BACKEND STREQUAL "opencl")
  add_compile_definitions(PM_HALIDE_BACKEND_OPENCL=1)
elseif(PM_HALIDE_BACKEND STREQUAL "metal")
  add_compile_definitions(PM_HALIDE_BACKEND_METAL=1)
else()
  add_compile_definitions(PM_HALIDE_BACKEND_CPU=1)
endif()
add_compile_definitions(
  PM_HALIDE_BACKEND_NAME="${PM_HALIDE_BACKEND}"
  PM_HALIDE_TARGET_NAME="${PM_HALIDE_TARGET}")

find_package(Halide 21.0.0 EXACT REQUIRED)
set(PM_TEETH_WHITEN_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/teeth-whiten.rgb")
set(PM_TEETH_BRIGHT_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/teeth-bright.rgb")
foreach(kind WHITEN BRIGHT)
  set(path "${PM_TEETH_${kind}_LUT}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SIZE "${path}" bytes)
  file(SHA256 "${path}" digest)
  if(kind STREQUAL "WHITEN")
    set(expected "1c783ab2b335b8d036c77ce99347c18b73d0fc4b92edb3a39471210c339ba2ed")
  else()
    set(expected "112f2d16c36cfdfda00e902d7467820b0fd175b14b10f5c80ef611b21fb8a6f7")
  endif()
  if(NOT bytes EQUAL 786432 OR NOT digest STREQUAL expected)
    message(FATAL_ERROR "Original teeth ${kind} LUT does not match its verified source")
  endif()
endforeach()
add_compile_definitions(PM_TEETH_WHITEN_LUT_PATH="${PM_TEETH_WHITEN_LUT}"
  PM_TEETH_BRIGHT_LUT_PATH="${PM_TEETH_BRIGHT_LUT}")

set(PM_SKIN_WHITEN_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/skin-whiten.rgb")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PM_SKIN_WHITEN_LUT}")
file(SIZE "${PM_SKIN_WHITEN_LUT}" _skin_whiten_bytes)
file(SHA256 "${PM_SKIN_WHITEN_LUT}" _skin_whiten_sha256)
if(NOT _skin_whiten_bytes EQUAL 786432 OR
   NOT _skin_whiten_sha256 STREQUAL "a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad")
  message(FATAL_ERROR "Original skin-whitening LUT does not match its verified source")
endif()
add_compile_definitions(PM_SKIN_WHITEN_LUT_PATH="${PM_SKIN_WHITEN_LUT}")
set(PM_SKIN_RUDDY_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/skin-ruddy.rgb")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PM_SKIN_RUDDY_LUT}")
file(SIZE "${PM_SKIN_RUDDY_LUT}" _skin_ruddy_bytes)
file(SHA256 "${PM_SKIN_RUDDY_LUT}" _skin_ruddy_sha256)
if(NOT _skin_ruddy_bytes EQUAL 786432 OR
   NOT _skin_ruddy_sha256 STREQUAL "fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0")
  message(FATAL_ERROR "Original skin-ruddy LUT does not match its verified source")
endif()
add_compile_definitions(PM_SKIN_RUDDY_LUT_PATH="${PM_SKIN_RUDDY_LUT}")
set(PM_SKIN_COLD_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/skin-cold.rgb")
set(PM_SKIN_WARM_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/skin-warm.rgb")
set(PM_SKIN_TINT_GREEN_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/skin-tint-green.rgb")
set(PM_SKIN_TINT_MAGENTA_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/skin-tint-magenta.rgb")
set(PM_SKIN_LIGHTNESS_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/skin-lightness.rgb")
set(_pm_COLD_sha "f8113b9bd53057d1ef58f817f973a5f57e67d927a3fb978f0d8a90e6a23fb712")
set(_pm_WARM_sha "83049ce75c2b68ea70d644b8037dd7231ad2cfd535e0ff7525ec7337d92afb11")
set(_pm_TINT_GREEN_sha "6b2c95ea7c2f381383020a3444105e46a6968aba812b85ecb304614f0b18937a")
set(_pm_TINT_MAGENTA_sha "da9d4ecb87b34e50fed98f0966bad8d6ca72e385aebfc7984e46a0c235e5f4d4")
set(_pm_LIGHTNESS_sha "6d208b9caad661fd5b1609df1cd99df2bdd33b56c43101bb807dfa8033152f71")
foreach(kind COLD WARM TINT_GREEN TINT_MAGENTA LIGHTNESS)
  set(path "${PM_SKIN_${kind}_LUT}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SIZE "${path}" bytes)
  file(SHA256 "${path}" digest)
  if(NOT bytes EQUAL 786432 OR NOT digest STREQUAL "${_pm_${kind}_sha}")
    message(FATAL_ERROR "Original skin ${kind} LUT does not match its verified source")
  endif()
  add_compile_definitions(PM_SKIN_${kind}_LUT_PATH="${path}")
endforeach()
set(PM_EYE_WHITE_AREA_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-white-area.lut")
set(PM_EYE_PUPIL_OTHER_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-pupil-other.lut")
set(PM_EYE_PUPIL_HIGHLIGHT_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-pupil-highlight.lut")
set(PM_EYE_PUPIL_SAT_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-pupil-sat.rgb")
set(_pm_EYE_WHITE_AREA_sha "ede962c9417cd69030f9030838b71332831e96f51a81b2d6dd6c98a36c03ca6d")
set(_pm_EYE_PUPIL_OTHER_sha "e1be16225f0adeb80e8b01701ee6312afecb51fef0e7a302e41755fbad983cc4")
set(_pm_EYE_PUPIL_HIGHLIGHT_sha "bde1b6e9886cd7551eedde55f2a58a2400bcafb55b463d53119ed11aeb999a8c")
set(_pm_EYE_PUPIL_SAT_sha "215c1dc8d363fcdefa1532b270319751b0416e97a2aae4a4ea933516aa5aacfe")
foreach(kind EYE_WHITE_AREA EYE_PUPIL_OTHER EYE_PUPIL_HIGHLIGHT EYE_PUPIL_SAT)
  set(path "${PM_${kind}_LUT}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SIZE "${path}" bytes)
  file(SHA256 "${path}" digest)
  if(kind STREQUAL "EYE_PUPIL_SAT")
    set(expected_bytes 786432)
  else()
    set(expected_bytes 256)
  endif()
  if(NOT bytes EQUAL expected_bytes OR NOT digest STREQUAL "${_pm_${kind}_sha}")
    message(FATAL_ERROR "Original BrightEye ${kind} asset does not match its verified source")
  endif()
  add_compile_definitions(PM_${kind}_LUT_PATH="${path}")
endforeach()
set(PM_LIP_LUMA_NEG_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/lip-luma-neg.rgb")
set(PM_LIP_LUMA_POS_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/lip-luma-pos.rgb")
set(PM_LIP_SAT_NEG_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/lip-sat-neg.rgb")
set(PM_LIP_SAT_POS_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/lip-sat-pos.rgb")
set(PM_EYE_LUMA_NEG_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-luma-neg.rgb")
set(PM_EYE_LUMA_POS_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-luma-pos.rgb")
set(PM_EYE_SAT_NEG_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-sat-neg.rgb")
set(PM_EYE_SAT_POS_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eye-sat-pos.rgb")
set(PM_EYESHADOW_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eyeshadow-lut.rgb")
set(PM_EYEBROW_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/pixcake/eyebrow-lut.rgb")
foreach(kind LIP_LUMA_NEG LIP_LUMA_POS LIP_SAT_NEG LIP_SAT_POS EYE_LUMA_NEG EYE_LUMA_POS EYE_SAT_NEG EYE_SAT_POS EYESHADOW EYEBROW)
  set(path "${PM_${kind}_LUT}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SIZE "${path}" bytes)
  if(NOT bytes EQUAL 786432)
    message(FATAL_ERROR "Makeup ${kind} LUT must be 786432 bytes")
  endif()
  add_compile_definitions(PM_${kind}_LUT_PATH="${path}")
endforeach()

set(_pm_skin_preset_1_sha "84ff58396a8d46455623e28fcc5a386378b4fefdcd592e360746cbb77cc88e85")
set(_pm_skin_preset_2_sha "f91eae69df36e0204ae37e517234efb496f42df08130a7bf648d48e8a1f5ee68")
set(_pm_skin_preset_3_sha "706af7c61ac897ea7a5b757856da79f931fdbf2cacea23375bd7841d60720953")
set(_pm_skin_preset_4_sha "08ae72244a6e4f2781d3347b6c442c917851f87dd6d6736e2d845b2474ae0a2a")
set(_pm_skin_preset_5_sha "8a321df69ed2fd1625cddc457535ac16652fde36c0ddf269c20a91f51997ac0f")
set(_pm_skin_preset_6_sha "7dddec1bbc744c5cf849cb672fa700d9519f81dd5cd106602511d5cf2e7664af")
set(_pm_skin_preset_7_sha "5b8e3c0ddf8b686fb7fdda6116d7c79c06dabbb8fb5e9b8dfcbbbc0ea75b69ba")
set(_pm_skin_preset_8_sha "e592caebafae297f5807909752538820461cba68f548217085d0954a349b1c0a")
set(_pm_portrait_extra_deps "")
foreach(idx 1 2 3 4 5 6 7 8)
  set(PM_SKIN_TONE_PRESET_${idx}_LUT "${CMAKE_CURRENT_SOURCE_DIR}/assets/portrait/skin-tone-preset-${idx}.rgb")
  set(path "${PM_SKIN_TONE_PRESET_${idx}_LUT}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SIZE "${path}" bytes)
  file(SHA256 "${path}" digest)
  if(NOT bytes EQUAL 786432 OR NOT digest STREQUAL "${_pm_skin_preset_${idx}_sha}")
    message(FATAL_ERROR "Skin tone preset ${idx} LUT failed integrity check")
  endif()
  add_compile_definitions(PM_SKIN_TONE_PRESET_${idx}_LUT_PATH="${path}")
  list(APPEND _pm_portrait_extra_deps "${path}")
endforeach()

set(PM_PORTRAIT_CONTOUR_ATLAS "${CMAKE_CURRENT_SOURCE_DIR}/assets/portrait/portrait-contour-maps.bin")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PM_PORTRAIT_CONTOUR_ATLAS}")
file(SIZE "${PM_PORTRAIT_CONTOUR_ATLAS}" _pm_contour_bytes)
file(SHA256 "${PM_PORTRAIT_CONTOUR_ATLAS}" _pm_contour_sha)
if(NOT _pm_contour_bytes EQUAL 131072 OR
   NOT _pm_contour_sha STREQUAL "4d1b40f636a16c406f7854033f8934b7158b614394c9c1b509a87ac08e19e186")
  message(FATAL_ERROR "Portrait contour atlas failed integrity check")
endif()
add_compile_definitions(PM_PORTRAIT_CONTOUR_ATLAS_PATH="${PM_PORTRAIT_CONTOUR_ATLAS}")
list(APPEND _pm_portrait_extra_deps "${PM_PORTRAIT_CONTOUR_ATLAS}")

set_source_files_properties(generator/tone_color.cpp PROPERTIES OBJECT_DEPENDS
  "${PM_SKIN_WHITEN_LUT};${PM_SKIN_RUDDY_LUT};${PM_TEETH_WHITEN_LUT};${PM_TEETH_BRIGHT_LUT};${PM_SKIN_COLD_LUT};${PM_SKIN_WARM_LUT};${PM_SKIN_TINT_GREEN_LUT};${PM_SKIN_TINT_MAGENTA_LUT};${PM_SKIN_LIGHTNESS_LUT};${PM_EYE_WHITE_AREA_LUT};${PM_EYE_PUPIL_OTHER_LUT};${PM_EYE_PUPIL_HIGHLIGHT_LUT};${PM_EYE_PUPIL_SAT_LUT};${PM_LIP_LUMA_NEG_LUT};${PM_LIP_LUMA_POS_LUT};${PM_LIP_SAT_NEG_LUT};${PM_LIP_SAT_POS_LUT};${PM_EYE_LUMA_NEG_LUT};${PM_EYE_LUMA_POS_LUT};${PM_EYE_SAT_NEG_LUT};${PM_EYE_SAT_POS_LUT};${PM_EYESHADOW_LUT};${PM_EYEBROW_LUT};${_pm_portrait_extra_deps}")

add_halide_generator(pm_generators
  SOURCES
    generator/pm_generators.cpp
    generator/source_cache.cpp
    generator/denoise_cache.cpp
    generator/custom_mask.cpp
    generator/remove_cache.cpp
    generator/ai_host.cpp
    generator/warp_cache.cpp
    generator/render.cpp
    generator/tone_color.cpp)
if(MSVC)
  # Match Linux/macOS 8MB+ default thread stack (Windows defaults to 1MB, causing deep Halide AST lowering to overflow).
  target_link_options(pm_generators PRIVATE /STACK:33554432)
endif()

add_halide_runtime(pm_runtime TARGETS ${PM_HALIDE_TARGET})

function(pm_add_aot target generator)
  add_halide_library(${target}
    FROM pm_generators
    GENERATOR ${generator}
    FUNCTION_NAME ${generator}
    USE_RUNTIME pm_runtime
    TARGETS ${PM_HALIDE_TARGET})
endfunction()

add_halide_library(pm_u1_candidate
  FROM pm_generators
  GENERATOR pm_u1_candidate
  FUNCTION_NAME pm_u1_candidate
  USE_RUNTIME pm_runtime
  TARGETS ${PM_HALIDE_TARGET}
  HEADER PM_U1_HEADER
  STMT PM_U1_STMT
  DEVICE_CODE PM_U1_DEVICE_CODE)

pm_add_aot(pm_u3_source_build pm_u3_source_build)
foreach(stage prepare gain finish accumulate develop blend)
  pm_add_aot(pm_denoise_${stage} pm_denoise_${stage})
endforeach()
pm_add_aot(pm_custom_mask_raster pm_custom_mask_raster)
pm_add_aot(pm_custom_mask_overlay pm_custom_mask_overlay)
pm_add_aot(pm_u3_source_mip pm_u3_source_mip)
pm_add_aot(pm_u6_detail_guide pm_u6_detail_guide)
pm_add_aot(pm_u6_inpaint_lookup pm_u6_inpaint_lookup)
pm_add_aot(pm_remove_patch pm_remove_patch)
pm_add_aot(pm_remove_scores pm_remove_scores)
pm_add_aot(pm_remove_preview pm_remove_preview)
pm_add_aot(pm_remove_eye pm_remove_eye)
pm_add_aot(pm_remove_dust pm_remove_dust)
pm_add_aot(pm_remove_visualize pm_remove_visualize)
pm_add_aot(pm_u3_source_analysis pm_u3_source_analysis)
pm_add_aot(pm_u8_tone_statistics pm_u8_tone_statistics)
pm_add_aot(pm_u8_source_rgb_statistics pm_u8_source_rgb_statistics)
pm_add_aot(pm_u3_source_preview pm_u3_source_preview)
pm_add_aot(pm_u3_source_preview_affine pm_u3_source_preview_affine)
pm_add_aot(pm_u3_ai_prepare pm_u3_ai_prepare)
pm_add_aot(pm_u3_ai_prepare_affine pm_u3_ai_prepare_affine)
pm_add_aot(pm_u3_ai_finite_copy pm_u3_ai_finite_copy)
pm_add_aot(pm_u3_lama_mask_prepare pm_u3_lama_mask_prepare)
pm_add_aot(pm_u3_ai_argmax pm_u3_ai_argmax)
pm_add_aot(pm_u3_mask_resample pm_u3_mask_resample)
pm_add_aot(pm_u3_skin_chroma_reference pm_u3_skin_chroma_reference)
pm_add_aot(pm_u3_skin_morphology pm_u3_skin_morphology)
pm_add_aot(pm_u3_stroke_raster pm_u3_stroke_raster)
pm_add_aot(pm_u3_lama_compose pm_u3_lama_compose)
pm_add_aot(pm_u3_lama_restore_compose pm_u3_lama_restore_compose)
pm_add_aot(pm_u3_semantic_mask pm_u3_semantic_mask)
pm_add_aot(pm_u4_warp_build pm_u4_warp_build)
pm_add_aot(pm_u4_byte_sidecar_cache pm_u4_byte_sidecar_cache)
pm_add_aot(pm_u4_float_sidecar_cache pm_u4_float_sidecar_cache)
pm_add_aot(pm_u4_mask_cache pm_u4_mask_cache)
pm_add_aot(pm_u4_render_geometry pm_u4_render_geometry)

add_halide_library(pm_u5_render_preview
  FROM pm_generators
  GENERATOR pm_u5_render
  FUNCTION_NAME pm_u5_render_preview
  USE_RUNTIME pm_runtime
  TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=false
  HEADER PM_U5_PREVIEW_HEADER
  C_SOURCE PM_U5_PREVIEW_C_SOURCE
  DEVICE_CODE PM_U5_PREVIEW_DEVICE_CODE)
add_halide_library(pm_u5_render_export
  FROM pm_generators
  GENERATOR pm_u5_render
  FUNCTION_NAME pm_u5_render_export
  USE_RUNTIME pm_runtime
  TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=true
  HEADER PM_U5_EXPORT_HEADER
  C_SOURCE PM_U5_EXPORT_C_SOURCE
  DEVICE_CODE PM_U5_EXPORT_DEVICE_CODE)

add_library(pm_candidate_bridge STATIC runtime/candidate_bridge.cpp)
add_halide_library(pm_u5_render_hdr
  FROM pm_generators GENERATOR pm_u5_render FUNCTION_NAME pm_u5_render_hdr
  USE_RUNTIME pm_runtime TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=true float_variant=true
  HEADER PM_U5_HDR_HEADER C_SOURCE PM_U5_HDR_C_SOURCE DEVICE_CODE PM_U5_HDR_DEVICE_CODE)
add_halide_library(pm_u5_render_pixcake_preview
  FROM pm_generators GENERATOR pm_u5_render FUNCTION_NAME pm_u5_render_pixcake_preview
  USE_RUNTIME pm_runtime TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=false enable_portraiture=true
  HEADER PM_U5_PIXCAKE_PREVIEW_HEADER C_SOURCE PM_U5_PIXCAKE_PREVIEW_C_SOURCE
  DEVICE_CODE PM_U5_PIXCAKE_PREVIEW_DEVICE_CODE)
add_halide_library(pm_u5_render_pixcake_export
  FROM pm_generators GENERATOR pm_u5_render FUNCTION_NAME pm_u5_render_pixcake_export
  USE_RUNTIME pm_runtime TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=true enable_portraiture=true
  HEADER PM_U5_PIXCAKE_EXPORT_HEADER C_SOURCE PM_U5_PIXCAKE_EXPORT_C_SOURCE
  DEVICE_CODE PM_U5_PIXCAKE_EXPORT_DEVICE_CODE)
add_halide_library(pm_u5_render_pixcake_hdr
  FROM pm_generators GENERATOR pm_u5_render FUNCTION_NAME pm_u5_render_pixcake_hdr
  USE_RUNTIME pm_runtime TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=true float_variant=true enable_portraiture=true
  HEADER PM_U5_PIXCAKE_HDR_HEADER C_SOURCE PM_U5_PIXCAKE_HDR_C_SOURCE
  DEVICE_CODE PM_U5_PIXCAKE_HDR_DEVICE_CODE)

add_halide_library(pm_u5_prepare_portraiture
  FROM pm_generators GENERATOR pm_u5_render FUNCTION_NAME pm_u5_prepare_portraiture
  USE_RUNTIME pm_runtime TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=true enable_portraiture=true prepare_portraiture=true
  HEADER PM_U5_PREPARE_PORTRAITURE_HEADER C_SOURCE PM_U5_PREPARE_PORTRAITURE_C_SOURCE
  DEVICE_CODE PM_U5_PREPARE_PORTRAITURE_DEVICE_CODE)
add_halide_library(pm_u5_render_prepared_export
  FROM pm_generators GENERATOR pm_u5_render FUNCTION_NAME pm_u5_render_prepared_export
  USE_RUNTIME pm_runtime TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=true enable_portraiture=true use_prepared_portraiture=true
  HEADER PM_U5_PREPARED_EXPORT_HEADER C_SOURCE PM_U5_PREPARED_EXPORT_C_SOURCE
  DEVICE_CODE PM_U5_PREPARED_EXPORT_DEVICE_CODE)
add_halide_library(pm_u5_render_prepared_hdr
  FROM pm_generators GENERATOR pm_u5_render FUNCTION_NAME pm_u5_render_prepared_hdr
  USE_RUNTIME pm_runtime TARGETS ${PM_HALIDE_TARGET}
  PARAMS export_schedule=true float_variant=true enable_portraiture=true use_prepared_portraiture=true
  HEADER PM_U5_PREPARED_HDR_HEADER C_SOURCE PM_U5_PREPARED_HDR_C_SOURCE
  DEVICE_CODE PM_U5_PREPARED_HDR_DEVICE_CODE)

set(_pm_use_cuda_native FALSE)
if(PM_HALIDE_BACKEND STREQUAL "cuda" AND UNIX AND NOT APPLE AND PM_HALIDE_TARGET STREQUAL "host-cuda-cuda_capability_86")
  set(_pm_use_cuda_native TRUE)
endif()
if(_pm_use_cuda_native)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_package(ZLIB REQUIRED)
  set(PM_CUDA_BIN "/opt/cuda/bin" CACHE PATH "Pinned official CUDA tools")
  set(_pm_native_script "${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/build-halide-cuda-native.py")
  set(_pm_native_dir "${CMAKE_CURRENT_BINARY_DIR}/cuda-native")
  set(_pm_native_object "${_pm_native_dir}/cuda_native_images.o")
  # shortcut: legacy HDR retains PTX within 8 MiB; extend native coverage after verified compression savings.
  add_custom_command(OUTPUT "${_pm_native_object}" "${_pm_native_dir}/cuda-native-build.json"
    COMMAND "${Python3_EXECUTABLE}" "${_pm_native_script}"
      --ptx "${PM_U5_PIXCAKE_PREVIEW_DEVICE_CODE}"
      --ptx "${PM_U5_PREPARE_PORTRAITURE_DEVICE_CODE}"
      --ptx "${PM_U5_PREPARED_EXPORT_DEVICE_CODE}"
      --ptx "${PM_U5_PREPARED_HDR_DEVICE_CODE}"
      --ptx "${PM_U5_PIXCAKE_EXPORT_DEVICE_CODE}"
      --maxntid 16,16,1 --cuda-bin "${PM_CUDA_BIN}" --cxx "${CMAKE_CXX_COMPILER}"
      --output "${_pm_native_dir}"
    DEPENDS ${PM_U5_PIXCAKE_PREVIEW_DEVICE_CODE} ${PM_U5_PREPARE_PORTRAITURE_DEVICE_CODE}
      ${PM_U5_PREPARED_EXPORT_DEVICE_CODE} ${PM_U5_PREPARED_HDR_DEVICE_CODE}
      ${PM_U5_PIXCAKE_EXPORT_DEVICE_CODE}
      "${_pm_native_script}" runtime/cuda_native.h resource-budget.toml aot-manifest.toml
      "${PM_CUDA_BIN}/ptxas" "${PM_CUDA_BIN}/fatbinary"
    VERBATIM)
  set_source_files_properties("${_pm_native_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  add_library(pm_cuda_native STATIC runtime/cuda_native.cpp "${_pm_native_object}")
  target_link_libraries(pm_cuda_native PUBLIC ZLIB::ZLIB PRIVATE Halide::Runtime)
  # Halide imports are weak, so wrapping alone does not pull these archive members.
  target_link_options(pm_cuda_native INTERFACE
    "LINKER:--wrap=halide_cuda_initialize_kernels" "LINKER:--wrap=halide_set_error_handler"
    "LINKER:--undefined=__wrap_halide_cuda_initialize_kernels"
    "LINKER:--undefined=__wrap_halide_set_error_handler")
endif()

target_link_libraries(pm_candidate_bridge PRIVATE pm_u1_candidate)
target_compile_options(pm_candidate_bridge PRIVATE ${PM_WARN_FLAGS})

add_library(pm_source_bridge STATIC runtime/source_bridge.cpp runtime/denoise_bridge.cpp)
target_link_libraries(pm_source_bridge PRIVATE
  pm_denoise_prepare pm_denoise_gain pm_denoise_finish pm_denoise_accumulate pm_denoise_develop pm_denoise_blend
  pm_custom_mask_raster pm_custom_mask_overlay
  pm_remove_patch pm_remove_scores pm_remove_preview pm_remove_eye pm_remove_dust pm_remove_visualize
  pm_u3_source_build pm_u3_source_mip pm_u6_detail_guide pm_u6_inpaint_lookup
  pm_u3_source_analysis pm_u8_tone_statistics pm_u8_source_rgb_statistics
  pm_u3_source_preview
  pm_u3_source_preview_affine pm_u4_warp_build pm_u4_byte_sidecar_cache
  pm_u4_float_sidecar_cache pm_u4_mask_cache pm_u4_render_geometry
  pm_u5_render_preview pm_u5_render_export pm_u5_render_hdr
  pm_u5_render_pixcake_preview pm_u5_render_pixcake_export pm_u5_render_pixcake_hdr
  pm_u5_prepare_portraiture pm_u5_render_prepared_export pm_u5_render_prepared_hdr)
target_compile_options(pm_source_bridge PRIVATE ${PM_WARN_FLAGS})
if(_pm_use_cuda_native)
  target_link_libraries(pm_source_bridge PUBLIC pm_cuda_native)
  target_link_libraries(pm_candidate_bridge PUBLIC pm_cuda_native)
endif()

add_library(pm_ai_bridge STATIC runtime/ai_bridge.cpp)
target_link_libraries(pm_ai_bridge PRIVATE
  pm_u3_ai_prepare pm_u3_ai_prepare_affine pm_u3_ai_finite_copy pm_u3_lama_mask_prepare
  pm_u3_ai_argmax pm_u3_mask_resample pm_u3_skin_chroma_reference pm_u3_skin_morphology
  pm_u3_lama_restore_compose pm_u3_semantic_mask)
target_compile_options(pm_ai_bridge PRIVATE ${PM_WARN_FLAGS})

add_executable(pm_u3_generator_contract tests/generator_contract.cpp)
target_link_libraries(pm_u3_generator_contract PRIVATE
  pm_remove_preview pm_remove_eye pm_remove_dust pm_remove_visualize
  pm_u6_detail_guide pm_u6_inpaint_lookup pm_u8_tone_statistics
  pm_u8_source_rgb_statistics
  pm_u3_ai_prepare pm_u3_ai_prepare_affine pm_u3_ai_finite_copy pm_u3_lama_mask_prepare
  pm_u3_ai_argmax pm_u3_mask_resample pm_u3_skin_chroma_reference pm_u3_skin_morphology
  pm_u3_stroke_raster pm_u3_lama_compose pm_u3_lama_restore_compose pm_u3_semantic_mask
  pm_u4_warp_build pm_u4_byte_sidecar_cache pm_u4_float_sidecar_cache
  pm_u4_mask_cache pm_u4_render_geometry pm_u5_render_preview pm_u5_render_export pm_u5_render_hdr)
target_compile_options(pm_u3_generator_contract PRIVATE ${PM_WARN_FLAGS})

enable_testing()
if(_pm_use_cuda_native)
  add_executable(pm_runtime_native_contract tests/runtime_native_contract.cpp runtime/cuda_native.cpp)
  target_include_directories(pm_runtime_native_contract PRIVATE runtime)
  target_compile_options(pm_runtime_native_contract PRIVATE -UNDEBUG)
  target_link_libraries(pm_runtime_native_contract PRIVATE Halide::Runtime ZLIB::ZLIB)
  add_test(NAME pm_runtime_native_contract COMMAND pm_runtime_native_contract)
  add_dependencies(pm_u3_generator_contract pm_runtime_native_contract)
endif()
add_executable(pm_prepared_portraiture_contract tests/prepared_portraiture_contract.cpp)
target_link_libraries(pm_prepared_portraiture_contract PRIVATE Halide::Runtime pm_source_bridge)
target_include_directories(pm_prepared_portraiture_contract PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(pm_prepared_portraiture_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_prepared_portraiture_contract COMMAND pm_prepared_portraiture_contract)
add_executable(pm_source_half_contract tests/source_half_contract.cpp)
target_link_libraries(pm_source_half_contract PRIVATE Halide::Runtime pm_u3_source_build)
target_compile_options(pm_source_half_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_source_half_contract COMMAND pm_source_half_contract)
add_executable(pm_custom_mask_contract tests/custom_mask_contract.cpp)
target_link_libraries(pm_custom_mask_contract PRIVATE pm_custom_mask_raster pm_custom_mask_overlay)
target_compile_options(pm_custom_mask_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_custom_mask_contract COMMAND pm_custom_mask_contract)
add_test(NAME pm_u3_generator_contract COMMAND pm_u3_generator_contract)
add_executable(pm_lightcraft_color_contract tests/lightcraft_color_contract.cpp)
target_link_libraries(pm_lightcraft_color_contract PRIVATE Halide::Halide)
target_compile_options(pm_lightcraft_color_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_lightcraft_color_contract COMMAND pm_lightcraft_color_contract)
add_executable(pm_portraiture_cpu_contract tests/portraiture_cpu_contract.cpp)
target_link_libraries(pm_portraiture_cpu_contract PRIVATE Halide::Halide)
target_compile_options(pm_portraiture_cpu_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_portraiture_cpu_contract COMMAND pm_portraiture_cpu_contract)
add_executable(pm_moisturizing_contract tests/moisturizing_contract.cpp)
target_link_libraries(pm_moisturizing_contract PRIVATE Halide::Halide)
target_compile_options(pm_moisturizing_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_moisturizing_contract COMMAND pm_moisturizing_contract)
add_executable(pm_hlfreq_contract tests/hlfreq_contract.cpp)
target_link_libraries(pm_hlfreq_contract PRIVATE Halide::Halide)
target_compile_options(pm_hlfreq_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_hlfreq_contract COMMAND pm_hlfreq_contract)
add_executable(pm_skin_whiten_contract tests/skin_whiten_contract.cpp)
target_link_libraries(pm_skin_whiten_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_whiten_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_skin_whiten_contract COMMAND pm_skin_whiten_contract)
add_executable(pm_skin_color_contract tests/skin_color_contract.cpp)
target_link_libraries(pm_skin_color_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_color_contract PRIVATE ${PM_WARN_FLAGS})
set_source_files_properties(tests/skin_color_contract.cpp PROPERTIES OBJECT_DEPENDS
  "${PM_SKIN_WHITEN_LUT};${PM_SKIN_RUDDY_LUT}")
add_test(NAME pm_skin_color_contract COMMAND pm_skin_color_contract)
add_executable(pm_skin_temperature_contract tests/skin_temperature_contract.cpp)
target_link_libraries(pm_skin_temperature_contract PRIVATE Halide::Halide)
target_compile_options(pm_skin_temperature_contract PRIVATE ${PM_WARN_FLAGS})
set_source_files_properties(tests/skin_temperature_contract.cpp PROPERTIES OBJECT_DEPENDS
  "${PM_SKIN_WHITEN_LUT};${PM_SKIN_RUDDY_LUT};${PM_SKIN_COLD_LUT};${PM_SKIN_WARM_LUT};${PM_SKIN_TINT_GREEN_LUT};${PM_SKIN_TINT_MAGENTA_LUT}")
add_test(NAME pm_skin_temperature_contract COMMAND pm_skin_temperature_contract)
if(PM_HALIDE_BACKEND STREQUAL "cuda")
  add_test(NAME pm_skin_temperature_cuda_contract COMMAND pm_skin_temperature_contract cuda)
elseif(PM_HALIDE_BACKEND STREQUAL "opencl")
  add_test(NAME pm_skin_temperature_opencl_contract COMMAND pm_skin_temperature_contract opencl)
endif()
add_executable(pm_teeth_whiten_contract tests/teeth_whiten_contract.cpp)
target_link_libraries(pm_teeth_whiten_contract PRIVATE Halide::Halide)
target_compile_options(pm_teeth_whiten_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_teeth_whiten_contract COMMAND pm_teeth_whiten_contract)
add_executable(pm_bright_eye_contract tests/bright_eye_contract.cpp)
target_link_libraries(pm_bright_eye_contract PRIVATE Halide::Halide)
target_compile_options(pm_bright_eye_contract PRIVATE ${PM_WARN_FLAGS})
add_test(NAME pm_bright_eye_contract COMMAND pm_bright_eye_contract)
if(PM_HALIDE_BACKEND STREQUAL "cuda")
  add_test(NAME pm_bright_eye_cuda_contract COMMAND pm_bright_eye_contract cuda)
elseif(PM_HALIDE_BACKEND STREQUAL "opencl")
  add_test(NAME pm_bright_eye_opencl_contract COMMAND pm_bright_eye_contract opencl)
endif()

add_custom_target(pm_worker_aot_libs
  DEPENDS pm_runtime pm_u1_candidate pm_candidate_bridge pm_source_bridge pm_ai_bridge
          pm_denoise_prepare pm_denoise_gain pm_denoise_finish pm_denoise_accumulate pm_denoise_develop pm_denoise_blend
          pm_custom_mask_raster pm_custom_mask_overlay
          pm_u3_source_build pm_u3_source_mip pm_u6_detail_guide
          pm_u6_inpaint_lookup pm_u3_source_analysis pm_u8_tone_statistics
          pm_remove_patch pm_remove_scores pm_remove_preview pm_remove_eye pm_remove_dust pm_remove_visualize
          pm_u8_source_rgb_statistics
          pm_u3_source_preview pm_u3_source_preview_affine
          pm_u3_ai_prepare pm_u3_ai_prepare_affine pm_u3_ai_finite_copy pm_u3_lama_mask_prepare
          pm_u3_ai_argmax pm_u3_mask_resample pm_u3_skin_chroma_reference
          pm_u3_skin_morphology pm_u3_stroke_raster pm_u3_lama_compose
          pm_u3_lama_restore_compose pm_u3_semantic_mask
          pm_u4_warp_build pm_u4_byte_sidecar_cache pm_u4_float_sidecar_cache
          pm_u4_mask_cache pm_u4_render_geometry
          pm_u5_render_preview pm_u5_render_export pm_u5_render_hdr
          pm_u5_render_pixcake_preview pm_u5_render_pixcake_export pm_u5_render_pixcake_hdr
          pm_u5_prepare_portraiture pm_u5_render_prepared_export pm_u5_render_prepared_hdr)

add_custom_target(pm_u1_artifacts ALL
  DEPENDS pm_prepared_portraiture_contract pm_source_half_contract pm_custom_mask_raster pm_custom_mask_overlay pm_custom_mask_contract
          pm_runtime pm_u1_candidate pm_candidate_bridge pm_source_bridge pm_ai_bridge
          pm_u3_source_build pm_u3_source_mip pm_u6_detail_guide
          pm_u6_inpaint_lookup pm_u3_source_analysis pm_u8_tone_statistics
          pm_remove_patch pm_remove_scores pm_remove_preview pm_remove_eye pm_remove_dust pm_remove_visualize
          pm_u8_source_rgb_statistics
          pm_u3_source_preview pm_u3_source_preview_affine
          pm_u3_ai_prepare pm_u3_ai_prepare_affine pm_u3_ai_finite_copy pm_u3_lama_mask_prepare
          pm_u3_ai_argmax pm_u3_mask_resample pm_u3_skin_chroma_reference
          pm_u3_skin_morphology pm_u3_stroke_raster pm_u3_lama_compose
          pm_u3_lama_restore_compose pm_u3_semantic_mask
          pm_u4_warp_build pm_u4_byte_sidecar_cache pm_u4_float_sidecar_cache
          pm_u4_mask_cache pm_u4_render_geometry
          pm_u5_render_preview pm_u5_render_export pm_u5_render_hdr pm_u3_generator_contract
          pm_lightcraft_color_contract pm_portraiture_cpu_contract
          pm_moisturizing_contract pm_hlfreq_contract pm_skin_whiten_contract pm_skin_color_contract pm_skin_temperature_contract pm_teeth_whiten_contract pm_bright_eye_contract
          ${PM_U1_HEADER} ${PM_U1_STMT} ${PM_U1_DEVICE_CODE}
          ${PM_U5_PREVIEW_HEADER} ${PM_U5_PREVIEW_C_SOURCE}
          ${PM_U5_PREVIEW_DEVICE_CODE}
          ${PM_U5_EXPORT_HEADER} ${PM_U5_EXPORT_C_SOURCE}
          ${PM_U5_EXPORT_DEVICE_CODE}
          ${PM_U5_HDR_HEADER} ${PM_U5_HDR_C_SOURCE} ${PM_U5_HDR_DEVICE_CODE}
          ${PM_U5_PIXCAKE_PREVIEW_DEVICE_CODE}
          ${PM_U5_PIXCAKE_EXPORT_DEVICE_CODE}
          ${PM_U5_PIXCAKE_HDR_DEVICE_CODE})
