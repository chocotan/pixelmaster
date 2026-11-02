// Build/run instructions: assets/README.md. No engine or AI ABI required.
#include "../Theme.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCryptographicHash>
#include <QFile>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QRegularExpression>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPainter>
#include <QPushButton>
#include <QScrollArea>
#include <QSlider>
#include <QSvgRenderer>
#include <QToolButton>
#include <QVBoxLayout>
#include <cstdio>
#include <cstdlib>

static QStringList warnings;
static void check(bool condition, const char *message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
static void logMessage(QtMsgType type, const QMessageLogContext &, const QString &message) {
    if (type == QtWarningMsg || type == QtCriticalMsg || type == QtFatalMsg) warnings << message;
    std::fprintf(stderr, "%s\n", qPrintable(message));
}

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    qInstallMessageHandler(logMessage);
    check(argc >= 2, "pass qt/assets/source-manifest.json [screenshot.png]");
    QFile manifest(QString::fromLocal8Bit(argv[1]));
    check(manifest.open(QIODevice::ReadOnly), "manifest readable");
    const auto entries = QJsonDocument::fromJson(manifest.readAll()).object()["resources"].toArray();
    int svgCount = 0;
    for (const auto &value : entries) {
        const auto entry = value.toObject();
        const auto path = entry["resource_path"].toString();
        QFile file(path);
        check(file.open(QIODevice::ReadOnly), qPrintable(path));
        const QByteArray data = file.readAll();
        check(data.size() == entry["bytes"].toInt(), "resource length matches original");
        check(QCryptographicHash::hash(data, QCryptographicHash::Sha256).toHex() ==
                  entry["sha256"].toString().toLatin1(), "resource SHA256 matches original");
        if (path.endsWith(".svg")) {
            QSvgRenderer renderer(data);
            check(renderer.isValid(), qPrintable(path));
            ++svgCount;
        }
    }
    Theme::apply(app);
    check(app.styleSheet().size() > 270000, "both original QSS files and adapter loaded");
    check(!app.styleSheet().contains("@charset"), "Qt6 charset directives removed");
    check(!app.styleSheet().contains("url(\":resources/"), "Qt5 resource URLs normalized");
    auto references = QRegularExpression(QStringLiteral(R"(url\(\s*["']?([^\s"')]+))")).globalMatch(app.styleSheet());
    while (references.hasNext()) {
        const QString path = references.next().captured(1);
        check(QFile::exists(path), qPrintable(path));
    }
    check(app.palette().color(QPalette::HighlightedText) == QColor("#141414"), "yellow selection has dark text");

    QWidget shell;
    shell.setObjectName("main_window_background");
    shell.resize(1160, 900);
    auto *layout = new QVBoxLayout(&shell);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto *title = new QWidget;
    title->setObjectName("topBar");
    auto *titleLayout = new QHBoxLayout(title);
    titleLayout->setContentsMargins(10, 4, 10, 4);
    titleLayout->addWidget(new QLabel("PixCake · 原始 Qt 样式验证"));
    titleLayout->addStretch();
    auto *modes = new QWidget;
    modes->setObjectName("topModes");
    auto *modeLayout = new QHBoxLayout(modes);
    modeLayout->setContentsMargins(2, 0, 2, 0);
    for (const QString &text : {QStringLiteral("图库"), QStringLiteral("精修"), QStringLiteral("创意")}) {
        auto *button = new QToolButton;
        button->setObjectName("topMode");
        button->setText(text);
        button->setCheckable(true);
        button->setChecked(text == QStringLiteral("精修"));
        modeLayout->addWidget(button);
    }
    titleLayout->addWidget(modes);
    titleLayout->addStretch();
    auto *exportButton = new QPushButton("导出");
    exportButton->setObjectName("exportButton");
    titleLayout->addWidget(exportButton);
    layout->addWidget(title);
    auto *workspace = new QHBoxLayout;
    auto *gallery = new QListWidget;
    gallery->setObjectName("filmstripList");
    for (int i = 0; i < 12; ++i) gallery->addItem(QStringLiteral("照片 %1 · RAW").arg(i + 1));
    gallery->setCurrentRow(2);
    workspace->addWidget(gallery, 1);
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFixedWidth(372);
    auto *portrait = new QWidget;
    portrait->setObjectName("portraitPanel");
    auto *portraitLayout = new QVBoxLayout(portrait);
    portraitLayout->setContentsMargins(0, 4, 0, 4);
    auto *target = new QComboBox;
    target->addItems({"所有人", "女", "男", "儿童"});
    portraitLayout->addWidget(target);
    QSlider *focusedSlider = nullptr;
    const QStringList labels = {"祛斑祛痘", "祛油光（脸部）", "祛干斑（脸部）", "祛黑眼圈", "祛眼袋"};
    for (int groupIndex = 0; groupIndex < 5; ++groupIndex) {
        auto *group = new QWidget;
        group->setObjectName("toolGroup");
        auto *groupLayout = new QVBoxLayout(group);
        auto *header = new QLabel(QStringLiteral("%1 · 人像美化").arg(groupIndex + 1));
        header->setObjectName("groupTitle");
        groupLayout->addWidget(header);
        for (int i = 0; i < 5; ++i) {
            auto *row = new QHBoxLayout;
            auto *label = new QLabel(labels[i]);
            label->setObjectName("rowLabel");
            row->addWidget(label);
            auto *slider = new QSlider(Qt::Horizontal);
            slider->setValue(i * 20);
            row->addWidget(slider, 1);
            auto *number = new QLabel(QString::number(slider->value()));
            number->setObjectName("valueOutput");
            row->addWidget(number);
            groupLayout->addLayout(row);
            if (!focusedSlider) focusedSlider = slider;
        }
        portraitLayout->addWidget(group);
    }
    scroll->setWidget(portrait);
    workspace->addWidget(scroll);
    layout->addLayout(workspace, 1);
    auto *filmstrip = new QListWidget;
    filmstrip->setObjectName("filmstripList");
    filmstrip->setFlow(QListView::LeftToRight);
    filmstrip->setFixedHeight(80);
    for (int i = 0; i < 10; ++i) filmstrip->addItem(QStringLiteral(" %1 · portrait ").arg(i + 1));
    filmstrip->setCurrentRow(1);
    layout->addWidget(filmstrip);
    QLineEdit edit;
    QCheckBox checkbox("选中");
    edit.ensurePolished();
    checkbox.ensurePolished();
    shell.show();
    app.processEvents();
    focusedSlider->setFocus(Qt::TabFocusReason);
    app.processEvents();
    check(focusedSlider->focusPolicy() == Qt::StrongFocus, "slider StrongFocus restored");
    check(focusedSlider->hasFocus(), "slider receives keyboard focus");
    const int before = focusedSlider->value();
    QKeyEvent rightArrow(QEvent::KeyPress, Qt::Key_Right, Qt::NoModifier);
    QApplication::sendEvent(focusedSlider, &rightArrow);
    check(focusedSlider->value() == before + focusedSlider->singleStep(), "keyboard arrow adjusts slider");
    check(exportButton->focusPolicy() == Qt::StrongFocus, "button StrongFocus restored");
    check(checkbox.focusPolicy() == Qt::StrongFocus, "checkbox StrongFocus restored");
    check(edit.contextMenuPolicy() == Qt::DefaultContextMenu, "text editing context menu restored");
    check(title->height() == 40, "original 40px titlebar applied");
    check(portrait->findChildren<QSlider *>().size() == 25, "25 portrait sliders styled");
    check(portrait->palette().color(QPalette::Window) == QColor("#141414"), "original refine panel background");
    if (argc > 2) check(shell.grab().save(QString::fromLocal8Bit(argv[2])), "screenshot saved");
    for (const auto &message : warnings) {
        check(!message.contains("parse", Qt::CaseInsensitive) &&
              !message.contains("Unknown property") && !message.contains("Could not") &&
              !message.contains("Cannot"), qPrintable(message));
    }
    std::printf("PASS: %d original resources hashed, %d SVGs parsed, original QSS + 25 sliders + keyboard focus; Qt %s\n",
                int(entries.size()), svgCount, qVersion());
}
