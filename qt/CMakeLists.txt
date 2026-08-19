cmake_minimum_required(VERSION 3.21)

project(pixelmaster_qt
    VERSION 0.1.0
    DESCRIPTION "PixelMaster Qt desktop UI skeleton"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets)

add_executable(pixelmaster-qt
    main.cpp
    MainWindow.h
    MainWindow.cpp
    panels/GalleryPanel.h
    panels/GalleryPanel.cpp
    panels/CanvasPanel.h
    panels/CanvasPanel.cpp
    panels/AdjustmentPanel.h
    panels/AdjustmentPanel.cpp
    panels/FilmstripPanel.h
    panels/FilmstripPanel.cpp
    widgets/ResetSlider.h
    widgets/ResetSlider.cpp
    widgets/HistogramWidget.h
    widgets/HistogramWidget.cpp
)

target_include_directories(pixelmaster-qt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/panels
    ${CMAKE_CURRENT_SOURCE_DIR}/widgets
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Link the in-process Rust engine (cdylib + staticlib built by cargo).
set(PM_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src-tauri/target/release"
    CACHE PATH "pm-engine build output")

if(EXISTS "${PM_ENGINE_DIR}/libpm_engine.so")
    target_link_directories(pixelmaster-qt PRIVATE "${PM_ENGINE_DIR}")
    target_link_libraries(pixelmaster-qt PRIVATE pm_engine)
    set_target_properties(pixelmaster-qt PROPERTIES
        INSTALL_RPATH "${PM_ENGINE_DIR}"
        BUILD_RPATH "${PM_ENGINE_DIR}")
else()
    message(FATAL_ERROR
        "libpm_engine.so not found under ${PM_ENGINE_DIR}. "
        "Build it first: cargo build --release -p pm-engine")
endif()

target_link_libraries(pixelmaster-qt PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
)
