#pragma once

#include <QString>

class QApplication;

// Centralized visual tokens from design/DESIGN.md. Widgets opt in via
// objectName / dynamic properties instead of scattered inline style sheets.
namespace Theme {

namespace Colors {
extern const char *kBg;             // #16181D app/canvas background
extern const char *kSurface;        // #1E2128 panel background
extern const char *kSurface2;       // #262A33 raised surface
extern const char *kSurface3;       // #333845 border/pressed surface
extern const char *kCanvas;         // #16181D neutral canvas
extern const char *kLine;           // #2B303B hairlines
extern const char *kLineStrong;     // #333845 raised-surface border
extern const char *kText;           // #E8EAF0 primary text
extern const char *kMuted;          // #9BA1AE secondary text
extern const char *kDisabled;       // #5A606D disabled text
extern const char *kAccent;         // #6E8BFF primary accent
extern const char *kAccentSoft;     // subdued primary selection surface
extern const char *kAccentText;     // #6E8BFF selected text
extern const char *kAi;             // #9B7BFF AI accent
extern const char *kAiSoft;         // subdued AI selection surface
extern const char *kSuccess;        // #4CAF7D
extern const char *kWarning;        // #E0A44B
extern const char *kDanger;         // #E05C5C
extern const char *kHistogramBlue;  // #5C8DE0
} // namespace Colors

QString styleSheet();
void apply(QApplication &app);

} // namespace Theme
