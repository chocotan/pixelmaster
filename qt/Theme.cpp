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
const char *kSurface = "#202124";
const char *kSurface2 = "#272727";
const char *kSurface3 = "#363636";
const char *kCanvas = "#000000";
const char *kLine = "#303030";
const char *kLineStrong = "#424242";
const char *kText = "#D9D9D9";
const char *kMuted = "#B3B3B3";
const char *kDisabled = "#737373";
const char *kAccent = "#FFDD4C";
const char *kAccentSoft = "#363636";
const char *kAccentText = "#FFDD4C";
const char *kAi = "#FFDD4C";
const char *kAiSoft = "#363636";
const char *kSuccess = "#1CB95A";
const char *kWarning = "#FF9900";
const char *kDanger = "#FC5555";
const char *kHistogramBlue = "#3083FF";
} // namespace Colors

QIcon monochromeIcon(const QString &path, int size) {
    QPixmap pixmap(size, size);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    QSvgRenderer renderer(path);
    renderer.render(&painter);
    painter.setCompositionMode(QPainter::CompositionMode_SourceIn);
    painter.fillRect(pixmap.rect(), QColor(Colors::kText));
    painter.end();
    return QIcon(pixmap);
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
