#pragma once

#include <QString>

class QApplication;
class QIcon;

// Original PixCake QSS tokens; legacy widgets retain this shared color API.
// Extracted stylesheet/asset provenance is recorded in assets/source-manifest.json.
namespace Theme {

namespace Colors {
extern const char *kBg;             // #141414 shell/title background
extern const char *kSurface;        // #202124 panel background
extern const char *kSurface2;       // #272727 section surface
extern const char *kSurface3;       // #363636 raised/subsection surface
extern const char *kCanvas;         // #000000 mainStack/canvas
extern const char *kLine;           // #303030 hairlines
extern const char *kLineStrong;     // #424242 borders/popups
extern const char *kText;           // #D9D9D9 primary text (white 85%)
extern const char *kMuted;          // #B3B3B3 secondary text (white 70%)
extern const char *kDisabled;       // #737373 disabled text
extern const char *kAccent;         // #FFDD4C primary accent
extern const char *kAccentSoft;     // #363636 neutral selection surface
extern const char *kAccentText;     // #FFDD4C selected text
extern const char *kAi;             // #FFDD4C shared PixCake accent
extern const char *kAiSoft;         // #363636 neutral selection surface
extern const char *kSuccess;        // #1CB95A
extern const char *kWarning;        // #FF9900
extern const char *kDanger;         // #FC5555
extern const char *kHistogramBlue;  // #3083FF
} // namespace Colors

QIcon monochromeIcon(const QString &path, int size = 24);
QString styleSheet();
void apply(QApplication &app);

} // namespace Theme
