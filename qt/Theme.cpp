#include "Theme.h"

#include <QApplication>
#include <QFile>
#include <QFont>
#include <QFontDatabase>
#include <QPalette>
#include <QIcon>
#include <QPainter>
#include <QPixmap>
#include <QSvgRenderer>
#include <QRegularExpression>
#include <QDebug>

namespace Theme {
namespace Colors {
const char *kBg = "#141414";
const char *kSurface = "#1C1C20";
const char *kSurface2 = "#242429";
const char *kSurface3 = "#303037";
const char *kCanvas = "#0F0F12";
const char *kCanvasMat = "#17171B";
const char *kLine = "#2C2C32";
const char *kLineStrong = "#3E3E47";
const char *kText = "#ECECEF";
const char *kMuted = "#A2A2AD";
const char *kDisabled = "#686873";
const char *kAccent = "#FFDD4C";
const char *kAccentHover = "#FFE66D";
const char *kAccentInk = "#141414";
const char *kAccentSoft = "#332F1F";
const char *kAccentText = "#FFDD4C";
const char *kAi = "#FFDD4C";
const char *kAiSoft = "#2E2B1E";
const char *kSuccess = "#24C96B";
const char *kWarning = "#FFA629";
const char *kDanger = "#FC5555";
const char *kHistogramBlue = "#4A90E8";
const char *kHistRed = "#E8554E";
const char *kHistGreen = "#4BC475";
const char *kHistBlue = "#4A90E8";
const char *kKelvinCool = "#3878C8";
const char *kKelvinWarm = "#F2B441";
const char *kTintGreen = "#46A862";
const char *kTintMagenta = "#C852A6";
} // namespace Colors

QIcon monochromeIcon(const QString &path, int size) {
    QSvgRenderer renderer(path);
    auto renderTinted = [&](const QColor &color) {
        QPixmap pixmap(size * 2, size * 2);
        pixmap.setDevicePixelRatio(2.0);
        pixmap.fill(Qt::transparent);
        QPainter painter(&pixmap);
        painter.setRenderHint(QPainter::Antialiasing, true);
        renderer.render(&painter, QRectF(0, 0, size, size));
        painter.setCompositionMode(QPainter::CompositionMode_SourceIn);
        painter.fillRect(QRect(0, 0, size * 2, size * 2), color);
        painter.end();
        return pixmap;
    };
    QIcon icon;
    const QPixmap normalOff = renderTinted(QColor(Colors::kMuted));
    const QPixmap activeOff = renderTinted(QColor(Colors::kText));
    const QPixmap checkedOn = renderTinted(QColor(Colors::kAccent));
    const QPixmap disabled = renderTinted(QColor(Colors::kDisabled));
    icon.addPixmap(normalOff, QIcon::Normal, QIcon::Off);
    icon.addPixmap(activeOff, QIcon::Active, QIcon::Off);
    icon.addPixmap(checkedOn, QIcon::Normal, QIcon::On);
    icon.addPixmap(checkedOn, QIcon::Active, QIcon::On);
    icon.addPixmap(checkedOn, QIcon::Selected, QIcon::On);
    icon.addPixmap(disabled, QIcon::Disabled, QIcon::Off);
    icon.addPixmap(disabled, QIcon::Disabled, QIcon::On);
    return icon;
}

QString styleSheet() {
    QString qss;
#ifdef Q_OS_MACOS
    const QString platform = QStringLiteral("mac");
#else
    const QString platform = QStringLiteral("win");
#endif
    const QStringList paths = {
        QStringLiteral(":/resources/theme/style/%1/TSWidgets.css").arg(platform),
        QStringLiteral(":/resources/qss/pixcake-%1.css").arg(platform),
        QStringLiteral(":/pixcake/legacy-widgets.qss")};
    for (const QString &path : paths) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) {
            qWarning().noquote() << "PixCake theme resource unavailable:" << path << file.errorString();
            continue;
        }
        QString sheet = QString::fromUtf8(file.readAll());
        // Qt6 QSS cannot parse concatenated CSS @charset directives.
        sheet.remove(QRegularExpression(QStringLiteral(R"(@charset\s+[^;]+;)")));
        // Original Qt5 paths also use :resources/ and relative resources/ URLs.
        sheet.replace(QRegularExpression(QStringLiteral(R"((url\(\s*["']?):?/?resources/)")),
                      QStringLiteral("\\1:/resources/"));
        qss += sheet;
        qss += QLatin1Char('\n');
    }
    return qss;
}

void apply(QApplication &app) {
    QApplication::setStyle(QStringLiteral("Fusion"));
    const QStringList families = QFontDatabase::families();
    QFont font = app.font();
    for (const QString &candidate :
         {QStringLiteral("Noto Sans CJK SC"), QStringLiteral("Noto Sans SC"),
          QStringLiteral("Inter"), QStringLiteral("Microsoft YaHei")}) {
        if (families.contains(candidate)) {
            font.setFamily(candidate);
            break;
        }
    }
    font.setPixelSize(12);
    app.setFont(font);

    QPalette palette = app.palette();
    palette.setColor(QPalette::Window, QColor(Colors::kBg));
    palette.setColor(QPalette::WindowText, QColor(Colors::kText));
    palette.setColor(QPalette::Base, QColor(Colors::kSurface));
    palette.setColor(QPalette::AlternateBase, QColor(Colors::kSurface2));
    palette.setColor(QPalette::Text, QColor(Colors::kText));
    palette.setColor(QPalette::Button, QColor(Colors::kSurface3));
    palette.setColor(QPalette::ButtonText, QColor(Colors::kText));
    palette.setColor(QPalette::Highlight, QColor(Colors::kAccent));
    palette.setColor(QPalette::HighlightedText, QColor(Colors::kBg));
    palette.setColor(QPalette::PlaceholderText, QColor(Colors::kMuted));
    palette.setColor(QPalette::ToolTipBase, QColor(Colors::kLineStrong));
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
