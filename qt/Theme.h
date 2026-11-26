#pragma once

#include <QString>

class QApplication;
class QIcon;

// Original PixCake QSS tokens; legacy widgets retain this shared color API.
// Extracted stylesheet/asset provenance is recorded in assets/source-manifest.json.
namespace Theme {

namespace Colors {
extern const char *kBg;             // #141414 shell/title background
extern const char *kSurface;        // #1C1C20 panel background
extern const char *kSurface2;       // #242429 section surface
extern const char *kSurface3;       // #303037 raised/subsection surface
extern const char *kCanvas;         // #0F0F12 darkroom canvas stage
extern const char *kCanvasMat;      // #17171B darkroom mat surround
extern const char *kLine;           // #2C2C32 hairlines
extern const char *kLineStrong;     // #3E3E47 borders/popups
extern const char *kText;           // #ECECEF primary text
extern const char *kMuted;          // #A2A2AD secondary text
extern const char *kDisabled;       // #686873 disabled text
extern const char *kAccent;         // #FFDD4C primary PixCake gold accent
extern const char *kAccentHover;    // #FFE66D hover gold accent
extern const char *kAccentInk;      // #141414 dark ink on gold accent
extern const char *kAccentSoft;     // #332F1F warm gold selection surface
extern const char *kAccentText;     // #FFDD4C selected text
extern const char *kAi;             // #FFDD4C shared PixCake AI accent
extern const char *kAiSoft;         // #2E2B1E AI card surface
extern const char *kSuccess;        // #24C96B
extern const char *kWarning;        // #FFA629
extern const char *kDanger;         // #FC5555
extern const char *kHistogramBlue;  // #4A90E8
extern const char *kHistRed;        // #E8554E
extern const char *kHistGreen;      // #4BC475
extern const char *kHistBlue;       // #4A90E8
extern const char *kKelvinCool;     // #3878C8
extern const char *kKelvinWarm;     // #F2B441
extern const char *kTintGreen;      // #46A862
extern const char *kTintMagenta;    // #C852A6
} // namespace Colors

QIcon monochromeIcon(const QString &path, int size = 24);
QString styleSheet();
void apply(QApplication &app);

} // namespace Theme
