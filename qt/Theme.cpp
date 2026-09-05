#include "Theme.h"

#include <QApplication>
#include <QFont>
#include <QFontDatabase>
#include <QPalette>

namespace Theme {
namespace Colors {
const char *kBg = "#16181D";
const char *kSurface = "#1E2128";
const char *kSurface2 = "#262A33";
const char *kSurface3 = "#333845";
const char *kCanvas = "#16181D";
const char *kLine = "#2B303B";
const char *kLineStrong = "#333845";
const char *kText = "#E8EAF0";
const char *kMuted = "#9BA1AE";
const char *kDisabled = "#5A606D";
const char *kAccent = "#6E8BFF";
const char *kAccentSoft = "#29304A";
const char *kAccentText = "#6E8BFF";
const char *kAi = "#9B7BFF";
const char *kAiSoft = "#322B4A";
const char *kSuccess = "#4CAF7D";
const char *kWarning = "#E0A44B";
const char *kDanger = "#E05C5C";
const char *kHistogramBlue = "#5C8DE0";
} // namespace Colors

QString styleSheet() {
    QString qss = QStringLiteral(R"QSS(
QMainWindow, QDialog { background: $BG; }
QWidget { color: $PRIMARY; }
QLabel { background: transparent; }
QLabel:disabled { color: $DISABLED; }

QStatusBar { background: $PANEL; border-top: 1px solid $HAIRLINE; color: $SECONDARY; font-size: 12px; }
QStatusBar::item { border: none; }
QToolTip { background: $RAISED; color: $PRIMARY; border: 1px solid $BORDER;
           border-radius: 4px; padding: 4px 8px; }

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px 2px 2px 0; }
QScrollBar::handle:vertical { background: $BORDER; border-radius: 4px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: $DISABLED; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0 2px 2px 2px; }
QScrollBar::handle:horizontal { background: $BORDER; border-radius: 4px; min-width: 28px; }
QScrollBar::handle:horizontal:hover { background: $DISABLED; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

QMenu { background: $RAISED; border: 1px solid $BORDER; padding: 4px; }
QMenu::item { padding: 6px 24px 6px 12px; border-radius: 4px; }
QMenu::item:selected { background: $ACCENT_SOFT; color: $PRIMARY; }
QMenu::item:disabled { color: $DISABLED; }
QMenu::indicator { width: 14px; height: 14px; }

QLineEdit { background: $RAISED; border: 1px solid $BORDER; border-radius: 4px;
            padding: 0 10px; min-height: 32px; selection-background-color: $ACCENT; }
QLineEdit:focus { border-color: $ACCENT; }
QLineEdit:disabled { background: $PANEL; color: $DISABLED; border-color: $HAIRLINE; }
QComboBox { background: $RAISED; border: 1px solid $BORDER; border-radius: 4px;
            min-height: 28px; padding: 0 8px; }
QComboBox:focus { border-color: $ACCENT; }
QComboBox:disabled { background: $PANEL; color: $DISABLED; border-color: $HAIRLINE; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView { background: $RAISED; border: 1px solid $BORDER;
                              selection-background-color: $ACCENT_SOFT; selection-color: $PRIMARY;
                              outline: none; }

QPushButton { background: $RAISED; border: 1px solid $BORDER; border-radius: 4px;
              padding: 6px 14px; min-height: 20px; }
QPushButton:hover { border-color: $DISABLED; }
QPushButton:pressed { background: $SURFACE3; }
QPushButton:focus { border-color: $ACCENT; }
QPushButton:disabled { color: $DISABLED; background: $PANEL; border-color: $HAIRLINE; }

QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: $HAIRLINE; }
QSlider::sub-page:horizontal { background: $ACCENT; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -6px 0;
                             border-radius: 7px; background: $PRIMARY; border: 2px solid $ACCENT; }
QSlider::handle:horizontal:hover { background: $ACCENT_SOFT; }
QSlider::handle:horizontal:disabled { background: $DISABLED; border-color: $DISABLED; }
QSlider::groove:horizontal:disabled { background: $HAIRLINE; }
QWidget#portraitPanel QSlider::sub-page:horizontal { background: $AI; }
QWidget#portraitPanel QSlider::handle:horizontal { border-color: $AI; }

QTabBar::tab { background: $PANEL; border: 1px solid $HAIRLINE; color: $SECONDARY;
               padding: 5px 10px; min-height: 20px; font-weight: 600; }
QTabBar::tab:selected { background: $ACCENT_SOFT; color: $ACCENT_TEXT; border-color: $ACCENT; }
QTabBar::tab:hover:!selected { background: $RAISED; }

/* ---------- app shell ---------- */
QWidget#sidebar { background: $PANEL; border-right: 1px solid $HAIRLINE; }
QWidget#brandRow { background: $PANEL; border-bottom: 1px solid $HAIRLINE; }
QLabel#brandName { font-size: 16px; font-weight: 700; color: $PRIMARY; }
QLabel#brandSub { font-size: 11px; color: $SECONDARY; }
QPushButton#newProjectButton { background: $ACCENT; border: 1px solid $ACCENT;
                               border-radius: 4px; color: $PRIMARY; font-weight: 600;
                               font-size: 13px; min-height: 38px; }
QPushButton#newProjectButton:hover { border-color: $PRIMARY; }
QPushButton#newProjectButton:pressed { background: $ACCENT_SOFT; }
QPushButton#newProjectButton:disabled { background: $HAIRLINE; border-color: $HAIRLINE; color: $DISABLED; }
QLabel#sideSection { font-size: 11px; font-weight: 700; color: $SECONDARY; }
QListWidget#projectList { background: transparent; border: none; outline: none; }
QListWidget#projectList::item { border: none; }
QFrame#projectRow { background: transparent; border-radius: 4px; }
QFrame#projectRow:hover { background: $RAISED; }
QFrame#projectRow[active="true"] { background: $ACCENT_SOFT; }
QLabel#projectThumb { background: $RAISED; border: 1px solid $HAIRLINE; border-radius: 4px; }
QLabel#projectName { font-weight: 600; font-size: 13px; }
QFrame#projectRow[active="true"] QLabel#projectName { color: $ACCENT_TEXT; }
QLabel#projectCount { color: $SECONDARY; font-size: 12px; }
QWidget#sidebarFooter { background: $PANEL; border-top: 1px solid $HAIRLINE; }
QLabel#sidebarCount { color: $SECONDARY; font-size: 12px; }
QPushButton#quietButton { background: $PANEL; border: 1px solid $BORDER;
                          border-radius: 4px; min-height: 30px; padding: 0 10px;
                          font-size: 12px; }
QPushButton#quietButton:hover { background: $RAISED; }
QPushButton#quietButton:pressed { background: $SURFACE3; }

QWidget#topBar { background: $PANEL; border-bottom: 1px solid $HAIRLINE; }
QLabel#topBarTitle { font-size: 17px; font-weight: 700; }
QLabel#topBarMeta { font-size: 12px; color: $SECONDARY; }
QPushButton#actionButton, QToolButton#actionButton {
    background: $RAISED; border: 1px solid $BORDER; border-radius: 4px;
    min-height: 34px; padding: 0 12px; font-weight: 600; }
QPushButton#actionButton:hover, QToolButton#actionButton:hover { border-color: $DISABLED; }
QPushButton#actionButton:pressed, QToolButton#actionButton:pressed { background: $SURFACE3; }
QPushButton#actionButton:focus, QToolButton#actionButton:focus { border-color: $ACCENT; }
QToolButton#moreButton { background: $RAISED; border: 1px solid $BORDER;
                         border-radius: 4px; min-height: 34px; min-width: 34px;
                         font-size: 16px; font-weight: 700; padding-bottom: 6px; }
QToolButton#moreButton:hover { border-color: $DISABLED; }
QToolButton#moreButton:pressed { background: $SURFACE3; }
QToolButton#moreButton::menu-indicator { image: none; width: 0; }

/* ---------- library page ---------- */
QWidget#libraryView { background: $BG; }
QWidget#libraryToolbar { background: $PANEL; border-bottom: 1px solid $HAIRLINE; }
QLabel#libraryTitle { font-size: 13px; font-weight: 700; }
QFrame#photoCard { background: $PANEL; border: 2px solid transparent; border-radius: 6px; }
QFrame#photoCard:hover { border: 2px solid $BORDER; }
QFrame#photoCard[selected="true"] { border: 2px solid $ACCENT; }
QLabel#cardName { font-weight: 600; font-size: 12px; }
QLabel#cardMeta { color: $SECONDARY; font-size: 12px; }
QToolButton#cardDelete { border: 1px solid $ERROR; border-radius: 4px;
                         background: $PANEL; color: $ERROR; padding: 1px 7px;
                         font-size: 12px; }
QToolButton#cardDelete:hover { background: $ERROR; color: $PRIMARY; }
QToolButton#cardDelete:pressed { background: $BG; color: $ERROR; }
QWidget#libraryStatus { background: $PANEL; border-top: 1px solid $HAIRLINE; }
QLabel#libraryStatusText { color: $SECONDARY; font-size: 12px; }

/* ---------- editor page ---------- */
QWidget#stage { background: $CANVAS; }
QWidget#inspector { background: $PANEL; border-left: 1px solid $HAIRLINE; }
QWidget#histogramBox { background: $PANEL; border-bottom: 1px solid $HAIRLINE; }
QWidget#histogramView { background: $BG; border: 1px solid $HAIRLINE; border-radius: 4px; }
QLabel#histogramCaption { color: $SECONDARY; font-size: 12px; }
QLabel#cameraMeta { color: $SECONDARY; font-size: 12px; }
QWidget#tabStrip { background: $PANEL; border-bottom: 1px solid $HAIRLINE; }
QToolButton#inspectorTab { border: 1px solid transparent; border-radius: 4px; background: transparent;
                           color: $SECONDARY; font-weight: 600; padding: 5px 0; }
QToolButton#inspectorTab:hover { background: $RAISED; }
QToolButton#inspectorTab:checked { background: $ACCENT_SOFT; color: $ACCENT_TEXT; }
QToolButton#inspectorTab:focus { border-color: $ACCENT; }
QLabel#zoomLabel { background: $RAISED; border: 1px solid $BORDER;
                   border-radius: 4px; color: $PRIMARY; font-size: 12px; padding: 3px 8px; }
QToolButton#originalButton { background: $RAISED; border: 1px solid $BORDER;
                             border-radius: 4px; color: $PRIMARY; font-size: 12px;
                             min-height: 22px; padding: 0 9px; }
QToolButton#originalButton:hover { border-color: $ACCENT; color: $ACCENT_TEXT; }
QToolButton#originalButton:checked { background: $ACCENT; border-color: $ACCENT; color: $PRIMARY; }

QWidget#filmstrip { background: $PANEL; border-top: 1px solid $HAIRLINE; }
QListWidget#filmstripList { background: transparent; border: none; outline: none; }
QListWidget#filmstripList::item { border: 2px solid transparent; border-radius: 4px;
                                  background: $RAISED; color: $SECONDARY; }
QListWidget#filmstripList::item:selected { border: 2px solid $ACCENT; background: $ACCENT_SOFT; }

/* ---------- inspector panels ---------- */
QWidget#toolGroup { background: $PANEL; border-bottom: 1px solid $HAIRLINE; }
QWidget#groupHeader { background: $PANEL; }
QLabel#groupTitle { font-size: 13px; font-weight: 700; }
QToolButton#groupReset { border: none; background: transparent; color: $SECONDARY;
                         font-size: 12px; padding: 2px 6px; }
QToolButton#groupReset:hover { color: $ACCENT; }
QWidget#portraitPanel QToolButton#groupReset:hover { color: $AI; }
QToolButton#groupChevron { border: none; background: transparent; }
QLabel#sectionCaption { font-size: 11px; font-weight: 700; color: $SECONDARY; }
QLabel#rowLabel { color: $SECONDARY; font-size: 12px; }
QLabel#rowLabel:disabled { color: $DISABLED; }
QLabel#valueOutput { background: $RAISED; border: 1px solid $BORDER; border-radius: 4px;
                     color: $PRIMARY; font-size: 12px; padding: 2px 4px; }
QLabel#hslValue { color: $SECONDARY; font-size: 12px; }
QLabel#hslSwatch { border-radius: 3px; border: 1px solid $BORDER; }
QToolButton#chip { border: 1px solid $BORDER; border-radius: 4px; background: $RAISED;
                   color: $PRIMARY; padding: 4px 8px; }
QToolButton#chip:hover { background: $SURFACE3; }
QToolButton#chip:checked { background: $ACCENT_SOFT; border-color: $ACCENT; color: $ACCENT_TEXT; }
QToolButton#chip:focus { border-color: $ACCENT; }
QToolButton#chip:disabled { color: $DISABLED; background: $PANEL; border-color: $HAIRLINE; }
QToolButton#personChip { border: 2px solid transparent; border-radius: 6px;
                         background: $RAISED; color: $SECONDARY; padding: 4px; font-size: 11px; }
QToolButton#personChip:hover { border-color: $BORDER; color: $PRIMARY; }
QToolButton#personChip:checked { border-color: $AI; color: $AI; }
QToolButton#personChip:focus { border-color: $ACCENT; }
QToolButton#curveChannel { border: 1px solid $BORDER; border-radius: 4px; background: $RAISED;
                           color: $PRIMARY; padding: 4px 0; min-height: 26px; }
QToolButton#curveChannel:hover { background: $SURFACE3; }
QToolButton#curveChannel:checked { background: $ACCENT_SOFT; border-color: $ACCENT; color: $ACCENT_TEXT; }

/* ---------- local masks ---------- */
QLabel#localToolbarTitle { font-size: 13px; font-weight: 700; }
QToolButton#maskList { background: $RAISED; border: 1px solid $BORDER;
                       border-radius: 4px; color: $PRIMARY; font-weight: 600;
                       min-height: 32px; padding: 0 10px; }
QToolButton#maskList:hover, QToolButton#maskList:pressed {
                       background: $AI_SOFT; border-color: $AI; color: $AI; }
QToolButton#maskList:focus { border-color: $ACCENT; }
QToolButton#maskList::menu-indicator { image: none; width: 0; }
QMenu#maskListMenu { background: $RAISED; border: 1px solid $BORDER; padding: 4px; }
QMenu#maskListMenu::item { min-height: 20px; padding: 2px 24px 2px 10px; border-radius: 4px; }
QMenu#maskListMenu::item:checked { background: $AI_SOFT; color: $AI; }
QMenu#maskListMenu::item:disabled { color: $DISABLED; font-size: 11px;
                                    font-weight: 700; background: transparent; }
QToolButton#maskCreate { background: $AI; border: 1px solid $AI;
                         border-radius: 4px; color: $PRIMARY; font-weight: 600;
                         min-height: 32px; padding: 0 12px; }
QToolButton#maskCreate:hover { border-color: $PRIMARY; }
QToolButton#maskCreate::menu-indicator { image: none; width: 0; }
QFrame#maskItem { background: $PANEL; border: 1px solid $HAIRLINE; border-radius: 4px; }
QFrame#maskItem:hover { border-color: $AI; }
QFrame#maskItem[active="true"] { background: $AI_SOFT; border-color: $AI; }
QLabel#maskIndex { border: 2px solid $AI; border-radius: 14px; color: $AI;
                   font-size: 11px; font-weight: 700; background: $RAISED; }
QLabel#maskName { font-weight: 600; font-size: 12px; }
QLabel#maskType { color: $SECONDARY; font-size: 11px; }
QToolButton#maskVisibility { border: none; background: transparent; color: $SECONDARY;
                             font-size: 13px; padding: 2px 6px; }
QToolButton#maskVisibility:checked { color: $AI; }
QToolButton#maskDelete { border: 1px solid $ERROR; border-radius: 4px;
                         background: $PANEL; color: $ERROR; padding: 2px 8px;
                         font-size: 12px; }
QToolButton#maskDelete:hover { background: $ERROR; color: $PRIMARY; }
QLabel#maskEmpty { color: $SECONDARY; font-size: 12px; }
QLabel#localContext { color: $AI; font-size: 12px; font-weight: 600; }
QLabel#analysisStatus { color: $AI; font-size: 12px; }
)QSS");
    qss.replace(QStringLiteral("$ACCENT_SOFT"), QLatin1String(Colors::kAccentSoft));
    qss.replace(QStringLiteral("$ACCENT_TEXT"), QLatin1String(Colors::kAccentText));
    qss.replace(QStringLiteral("$SECONDARY"), QLatin1String(Colors::kMuted));
    qss.replace(QStringLiteral("$DISABLED"), QLatin1String(Colors::kDisabled));
    qss.replace(QStringLiteral("$SURFACE3"), QLatin1String(Colors::kSurface3));
    qss.replace(QStringLiteral("$AI_SOFT"), QLatin1String(Colors::kAiSoft));
    qss.replace(QStringLiteral("$HAIRLINE"), QLatin1String(Colors::kLine));
    qss.replace(QStringLiteral("$PRIMARY"), QLatin1String(Colors::kText));
    qss.replace(QStringLiteral("$BORDER"), QLatin1String(Colors::kLineStrong));
    qss.replace(QStringLiteral("$CANVAS"), QLatin1String(Colors::kCanvas));
    qss.replace(QStringLiteral("$RAISED"), QLatin1String(Colors::kSurface2));
    qss.replace(QStringLiteral("$PANEL"), QLatin1String(Colors::kSurface));
    qss.replace(QStringLiteral("$ACCENT"), QLatin1String(Colors::kAccent));
    qss.replace(QStringLiteral("$ERROR"), QLatin1String(Colors::kDanger));
    qss.replace(QStringLiteral("$AI"), QLatin1String(Colors::kAi));
    qss.replace(QStringLiteral("$BG"), QLatin1String(Colors::kBg));
    return qss;
}

void apply(QApplication &app) {
    QApplication::setStyle(QStringLiteral("Fusion"));
    // Prefer one CJK-capable family for both Chinese and Latin glyphs. Using
    // Inter first makes Qt fall back per glyph and produces mixed metrics.
    const QStringList families = QFontDatabase::families();
    QString family;
    for (const QString &candidate :
         {QStringLiteral("Noto Sans CJK SC"), QStringLiteral("Noto Sans SC"),
          QStringLiteral("Microsoft YaHei"), QStringLiteral("Inter")}) {
        if (families.contains(candidate)) {
            family = candidate;
            break;
        }
    }
    QFont font = app.font();
    if (!family.isEmpty()) font.setFamily(family);
    font.setPixelSize(13);
    app.setFont(font);

    QPalette palette = app.palette();
    palette.setColor(QPalette::Window, QColor(Colors::kBg));
    palette.setColor(QPalette::WindowText, QColor(Colors::kText));
    palette.setColor(QPalette::Base, QColor(Colors::kSurface));
    palette.setColor(QPalette::AlternateBase, QColor(Colors::kSurface2));
    palette.setColor(QPalette::Text, QColor(Colors::kText));
    palette.setColor(QPalette::Button, QColor(Colors::kSurface2));
    palette.setColor(QPalette::ButtonText, QColor(Colors::kText));
    palette.setColor(QPalette::Highlight, QColor(Colors::kAccent));
    palette.setColor(QPalette::HighlightedText, QColor(Colors::kText));
    palette.setColor(QPalette::PlaceholderText, QColor(Colors::kMuted));
    palette.setColor(QPalette::ToolTipBase, QColor(Colors::kSurface2));
    palette.setColor(QPalette::ToolTipText, QColor(Colors::kText));
    palette.setColor(QPalette::BrightText, QColor(Colors::kDanger));
    palette.setColor(QPalette::Link, QColor(Colors::kAccent));
    palette.setColor(QPalette::Disabled, QPalette::WindowText, QColor(Colors::kDisabled));
    palette.setColor(QPalette::Disabled, QPalette::Text, QColor(Colors::kDisabled));
    palette.setColor(QPalette::Disabled, QPalette::ButtonText, QColor(Colors::kDisabled));
    app.setPalette(palette);
    app.setStyleSheet(styleSheet());
}

} // namespace Theme
