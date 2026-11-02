# PixCake Qt asset port

The original assets here are copied byte-for-byte from the verified main EXE RCC extraction at `build/runtime/pixcake-ui/main/files/resources/`. `source-manifest.json` records each original Qt resource path, source file, byte length and SHA-256, as well as the source EXE/RCC hashes. `qt/pixcake.qrc` preserves the canonical `:/resources/...` aliases.

Copied subset: **218 / 1,876 source resources (11.62%)**, comprising **4 CSS/QSS, 161 SVG and 53 PNG**, totaling **2,931,888 bytes**. All **144 original QSS URL spellings** are covered; normalizing `:resources/`, `resources/` and `:/resources/` produces **142 distinct referenced files**, all included. The additional assets cover main-window, refine, sidebar and basic control/navigation icons. No JPG, model, original executable, RCC binary, web bundle or marketing photo is included. Some PNGs are retained because the original QSS directly references them.

`Theme::styleSheet()` loads the original platform TSWidgets stylesheet, then the original platform PixCake stylesheet, then `pixcake/legacy-widgets.qss`. The original CSS bytes are unchanged. The loader removes `@charset` directives and normalizes resource URLs for Qt6. The local adapter bridges existing object names to original titlebar/refine/section tokens, restores native keyboard focus/context menus disabled by the shipped stylesheet, and uses gray sliders with yellow focus/selection. `Theme::Colors` preserves its existing public symbols. The titlebar and refine panel are `#141414`, mainStack/canvas black, section surfaces `#272727`/`#363636`, supplementary panels `#202124`, active accent `#FFDD4C`; white 85%/70% text tokens are represented by `#D9D9D9`/`#B3B3B3`.

Existing adapter names include `topBar`, `sidebar`, `inspector`, `portraitPanel`, `toolGroup`, `groupHeader`, `rowLabel`, `valueOutput`, `libraryView`, `photoCard`, `filmstripList` and `inspectorTab`. Optional names available for the reconstructed shell are `topModes`, `topMode` (checkable button), `navigationRail`, `navigationButton` (checkable toolbutton), `exportButton`, `refinePresetPanel` and `refineNavigationBar`. `topBar`/`tsTitleBar` use exactly 40px with no added border. Original custom class selectors require their actual C++ types or an explicit object-name bridge; applying their class names to unrelated widgets does not recreate their behavior.

## Standalone Qt6 check

Run from the repository root (requires the installed Qt6 Widgets/Svg development tools):

```sh
mkdir -p build/runtime/pixcake-theme-check
rcc qt/pixcake.qrc -o build/runtime/pixcake-theme-check/qrc_pixcake.cpp
c++ -std=c++17 -fPIC qt/assets/theme-self-check.cpp qt/Theme.cpp \
  build/runtime/pixcake-theme-check/qrc_pixcake.cpp \
  $(pkg-config --cflags --libs Qt6Widgets Qt6Svg) \
  -o build/runtime/pixcake-theme-check/theme-self-check
QT_QPA_PLATFORM=offscreen build/runtime/pixcake-theme-check/theme-self-check \
  qt/assets/source-manifest.json \
  build/runtime/pixcake-theme-check/portrait-theme.png
```

The check reads and hashes every compiled resource, parses all 161 SVGs using QtSvg, applies both original QSS files and the adapter, constructs 25 portrait sliders plus top modes/filmstrip, checks focus policies and the exact titlebar height, and fails on stylesheet parse/unknown-property/missing-resource warnings. It was run successfully using **Qt 6.11.2**, with Noto Sans CJK SC available. The offscreen platform emits its harmless `This plugin does not support propagateSizeHints()` notification. The output image is a standalone style test fixture, **not a screenshot of the rebuilt application**.

## Source boundary

The extraction recovered original QSS and assets, not original `.ui`, QML, layout C++ or custom-widget painting/property implementations. Native evidence identifies `TSMainWindow → PlatformWindow → QWidget`, `CraftStage → QFrame`, `RefineStage → QWidget` and a local `TSQCefView` web host. Widget layout and application behavior must be reconstructed and reviewed separately. The asset percentage measures only the selected resource subset; it is not a percentage of original UI source recovered.

Main application/CMake/ABI integration is owned by the parent implementation. Add `pixcake.qrc` to the Qt target with AUTORCC enabled. This asset port changes no widget implementation, CMake file or model. The standalone check does not validate the engine ABI, the main application layout, macOS rendering, or pixel equality with the reference screenshot.
