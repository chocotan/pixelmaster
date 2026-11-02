cmake_minimum_required(VERSION 3.21)

project(pixelmaster_qt
    VERSION 0.1.0
    DESCRIPTION "PixelMaster Qt desktop editor with PixCake UI resources"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets Concurrent Svg)

add_executable(pixelmaster-qt
    main.cpp
    pixcake.qrc
    PortraitControls.h
    PortraitMask.h
    PortraitMask.cpp
    MainWindow.h
    MainWindow.cpp
    MainWindowEditing.cpp
    EditRequest.h
    Presets.h
    Presets.cpp
    BatchExportJob.h
    BatchExportJob.cpp
    BatchExportDialog.h
    BatchExportDialog.cpp
    AiRuntime.h
    AiRuntime.cpp
    ProjectStore.h
    ProjectStore.cpp
    CustomMasks.h
    CustomMasks.cpp
    Theme.h
    Theme.cpp
    panels/GalleryPanel.h
    panels/GalleryPanel.cpp
    panels/CanvasPanel.h
    panels/CanvasPanel.cpp
    panels/CropPanel.h
    panels/CropPanel.cpp
    panels/PresetPanel.h
    panels/PresetPanel.cpp
    panels/AdjustmentPanel.h
    panels/AdjustmentPanel.cpp
    panels/LocalTonePanel.h
    panels/LocalTonePanel.cpp
    panels/PortraitPanel.h
    panels/PortraitPanel.cpp
    panels/FilmstripPanel.h
    panels/FilmstripPanel.cpp
    widgets/ResetSlider.h
    widgets/ResetSlider.cpp
    widgets/HistogramWidget.h
    widgets/HistogramWidget.cpp
    widgets/CanvasView.h
    widgets/CanvasView.cpp
    widgets/CropOverlay.h
    widgets/CropOverlay.cpp
    widgets/CurveWidget.h
    widgets/CurveWidget.cpp
    widgets/HslGrid.h
    widgets/HslGrid.cpp
    widgets/ToolGroup.h
    widgets/ToolGroup.cpp
)

target_include_directories(pixelmaster-qt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/panels
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Link the engine directly; AiRuntime owns the AI cdylib through QLibrary.
set(PM_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src-tauri/target/release"
    CACHE PATH "pm-engine build output")
# scripts/lib/worker-version.sh owns the worker version used by build scripts.
if(DEFINED ENV{PM_WORKER_DIR} AND NOT "$ENV{PM_WORKER_DIR}" STREQUAL "")
    set(PM_WORKER_DIR "$ENV{PM_WORKER_DIR}" CACHE PATH "sealed Halide worker directory" FORCE)
else()
    set(PM_WORKER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../build/backend-workers-v36"
        CACHE PATH "sealed Halide worker directory")
endif()

if(EXISTS "${PM_ENGINE_DIR}/libpm_engine.so" AND EXISTS "${PM_ENGINE_DIR}/libpm_ai.so")
    target_link_directories(pixelmaster-qt PRIVATE "${PM_ENGINE_DIR}")
    target_link_libraries(pixelmaster-qt PRIVATE pm_engine)
    target_compile_definitions(pixelmaster-qt PRIVATE PM_AI_DEV_LIBRARY="${PM_ENGINE_DIR}/libpm_ai.so")
    set_target_properties(pixelmaster-qt PROPERTIES
        BUILD_RPATH "${PM_ENGINE_DIR}"
        INSTALL_RPATH "$ORIGIN/../lib")
else()
    message(FATAL_ERROR
        "libpm_engine.so and libpm_ai.so not found under ${PM_ENGINE_DIR}. "
        "Build first: cargo build --release --lib -p pm-engine -p pm-ai "
        "--features pm-engine/native-capi,pm-ai/native-capi")
endif()

target_link_libraries(pixelmaster-qt PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    Qt6::Concurrent
    Qt6::Svg
)

option(PM_BUILD_QT_TESTS "Build native Qt workflow acceptance targets" OFF)
if(PM_BUILD_QT_TESTS)
    enable_testing()
    find_package(Qt6 REQUIRED COMPONENTS Test)
    get_target_property(PM_QT_UI_SOURCES pixelmaster-qt SOURCES)
    list(REMOVE_ITEM PM_QT_UI_SOURCES main.cpp)
    foreach(check workflow boundaries crop presets batch_export editing stability portrait_mask)
        add_executable(pm_qt_${check} EXCLUDE_FROM_ALL tests/${check}.cpp ${PM_QT_UI_SOURCES})
        target_include_directories(pm_qt_${check} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/panels
            ${CMAKE_CURRENT_SOURCE_DIR}/widgets ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_directories(pm_qt_${check} PRIVATE "${PM_ENGINE_DIR}")
        target_compile_definitions(pm_qt_${check} PRIVATE PM_AI_DEV_LIBRARY="${PM_ENGINE_DIR}/libpm_ai.so")
        target_link_libraries(pm_qt_${check} PRIVATE pm_engine
            Qt6::Core Qt6::Gui Qt6::Widgets Qt6::Concurrent Qt6::Svg Qt6::Test)
        set_target_properties(pm_qt_${check} PROPERTIES BUILD_RPATH "${PM_ENGINE_DIR}")
        if(NOT check STREQUAL "workflow")
            if(check STREQUAL "batch_export")
                add_test(NAME pm_qt_${check} COMMAND pm_qt_${check} $<TARGET_FILE:pixelmaster-qt>)
            else()
                add_test(NAME pm_qt_${check} COMMAND pm_qt_${check})
            endif()
            set_tests_properties(pm_qt_${check} PROPERTIES RUN_SERIAL TRUE TIMEOUT 900)
        endif()
    endforeach()
endif()

include(GNUInstallDirs)
install(TARGETS pixelmaster-qt RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES "${PM_ENGINE_DIR}/libpm_engine.so" "${PM_ENGINE_DIR}/libpm_ai.so"
        DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(IS_DIRECTORY "${CMAKE_BINARY_DIR}/onnxruntime-gpu/lib")
    install(DIRECTORY "${CMAKE_BINARY_DIR}/onnxruntime-gpu"
            DESTINATION ${CMAKE_INSTALL_BINDIR} USE_SOURCE_PERMISSIONS)
endif()
foreach(backend cuda opencl cpu)
    if(EXISTS "${PM_WORKER_DIR}/pm-halide-worker-${backend}")
        install(PROGRAMS "${PM_WORKER_DIR}/pm-halide-worker-${backend}"
                DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
    if(EXISTS "${PM_WORKER_DIR}/aot-${backend}/aot-build-manifest.txt")
        install(FILES "${PM_WORKER_DIR}/aot-${backend}/aot-build-manifest.txt"
                DESTINATION ${CMAKE_INSTALL_LIBDIR}/PixelMaster/halide/${backend})
    endif()
endforeach()
if(EXISTS "${PM_WORKER_DIR}/aot-cuda/Halide-LICENSE.txt")
    install(FILES "${PM_WORKER_DIR}/aot-cuda/Halide-LICENSE.txt"
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/PixelMaster/halide
            RENAME Halide-LICENSE.txt)
endif()
install(FILES pixelmaster.desktop
        DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)

set(CPACK_PACKAGE_NAME "pixelmaster")
set(CPACK_PACKAGE_VENDOR "PixelMaster")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Native Qt6 RAW photo editor")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_GENERATOR "DEB")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "PixelMaster")
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
include(CPack)
