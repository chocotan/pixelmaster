#include "PresetPanel.h"
#include "Presets.h"

#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QLabel>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QUuid>
#include <QVBoxLayout>

PresetPanel::PresetPanel(QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("presetPanel"));
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(14, 14, 14, 14);
    layout->setSpacing(10);
    auto *header = new QHBoxLayout;
    auto *title = new QLabel(tr("效果预设"), this);
    title->setObjectName(QStringLiteral("portraitSectionTitle"));
    countLabel_ = new QLabel(tr("0 项"), this);
    countLabel_->setObjectName(QStringLiteral("cardMeta"));
    header->addWidget(title);
    header->addStretch();
    header->addWidget(countLabel_);
    layout->addLayout(header);
    auto *description = new QLabel(tr("保存全局调色与曲线，智能保留当前照片的裁剪、人像及局部蒙版。"), this);
    description->setObjectName(QStringLiteral("sectionCaption"));
    description->setWordWrap(true);
    layout->addWidget(description);
    list_ = new QListWidget(this);
    list_->setObjectName(QStringLiteral("presetList"));
    list_->setAccessibleName(tr("已保存的效果预设"));
    auto *vpLayout = new QVBoxLayout(list_->viewport());
    vpLayout->setContentsMargins(18, 24, 18, 24);
    vpLayout->addStretch();
    emptyHint_ = new QLabel(
        tr("暂无已保存预设\n\n在「调色」完成影调与曲线调整后\n点击下方「保存当前…」沉淀专属风格"),
        list_->viewport());
    emptyHint_->setObjectName(QStringLiteral("emptyStateCard"));
    emptyHint_->setAlignment(Qt::AlignCenter);
    emptyHint_->setWordWrap(true);
    emptyHint_->setAttribute(Qt::WA_TransparentForMouseEvents, true);
    vpLayout->addWidget(emptyHint_);
    vpLayout->addStretch();
    layout->addWidget(list_, 1);
    auto *row = new QHBoxLayout;
    row->setSpacing(8);
    save_ = new QPushButton(tr("保存当前…"), this);
    save_->setObjectName(QStringLiteral("presetSave"));
    load_ = new QPushButton(tr("载入文件…"), this);
    load_->setObjectName(QStringLiteral("presetLoad"));
    row->addWidget(save_);
    row->addWidget(load_);
    layout->addLayout(row);
    row = new QHBoxLayout;
    row->setSpacing(8);
    apply_ = new QPushButton(tr("应用预设"), this);
    apply_->setObjectName(QStringLiteral("presetApply"));
    remove_ = new QPushButton(tr("删除"), this);
    remove_->setObjectName(QStringLiteral("presetDelete"));
    row->addWidget(apply_);
    row->addWidget(remove_);
    layout->addLayout(row);
    status_ = new QLabel(this);
    status_->setObjectName(QStringLiteral("presetStatus"));
    status_->setWordWrap(true);
    layout->addWidget(status_);
    connect(save_, &QPushButton::clicked, this, &PresetPanel::saveCurrent);
    connect(load_, &QPushButton::clicked, this, &PresetPanel::loadFile);
    connect(remove_, &QPushButton::clicked, this, &PresetPanel::deleteSelected);
    connect(apply_, &QPushButton::clicked, this, [this] {
        if (auto *item = list_->currentItem()) applyPath(item->data(Qt::UserRole).toString());
    });
    connect(list_, &QListWidget::itemDoubleClicked, this, [this](QListWidgetItem *item) {
        applyPath(item->data(Qt::UserRole).toString());
    });
    connect(list_, &QListWidget::currentRowChanged, this, [this] { setPhoto(photo_); });
    refresh();
}

void PresetPanel::setPhoto(const QJsonObject &photo) {
    photo_ = photo;
    const bool hasPhoto = !photo_["path"].toString().isEmpty();
    save_->setEnabled(hasPhoto);
    load_->setEnabled(hasPhoto);
    const bool selected = list_->currentItem() != nullptr;
    apply_->setEnabled(hasPhoto && selected && list_->currentItem()->data(Qt::UserRole + 1).toBool());
    remove_->setEnabled(selected);
}

void PresetPanel::refresh() {
    const QString selected = list_->currentItem() ? list_->currentItem()->data(Qt::UserRole).toString() : QString();
    list_->clear();
    const QDir dir(EditPresets::directory());
    const auto files = dir.entryInfoList({QStringLiteral("*.pmpreset")}, QDir::Files, QDir::Name);
    if (files.size() > 128) status_->setText(tr("预设库超过 128 项，请整理后重试"));
    else status_->clear();
    for (const auto &file : files.mid(0, 128)) {
        QString error;
        const auto preset = EditPresets::load(file.absoluteFilePath(), &error);
        auto *item = new QListWidgetItem(preset.isEmpty() ? tr("无效：%1").arg(file.fileName()) : preset["name"].toString(), list_);
        item->setData(Qt::UserRole, file.absoluteFilePath());
        item->setData(Qt::UserRole + 1, !preset.isEmpty());
        item->setToolTip(preset.isEmpty() ? error : file.absoluteFilePath());
        if (file.absoluteFilePath() == selected) list_->setCurrentItem(item);
    }
    if (countLabel_) countLabel_->setText(tr("%1 项").arg(list_->count()));
    if (emptyHint_) emptyHint_->setVisible(list_->count() == 0);
    setPhoto(photo_);
}

void PresetPanel::applyPath(const QString &path) {
    if (photo_["path"].toString().isEmpty()) return;
    QString error;
    const auto preset = EditPresets::load(path, &error);
    if (preset.isEmpty()) { status_->setText(error); return; }
    const auto applied = EditPresets::apply(preset, photo_, &error);
    if (applied.isEmpty()) { status_->setText(error); return; }
    photo_ = applied;
    status_->setText(tr("已应用：%1").arg(preset["name"].toString()));
    emit photoApplied(applied);
}

void PresetPanel::saveCurrent() {
    if (photo_["path"].toString().isEmpty()) return;
    const QDir dir(EditPresets::directory());
    if (dir.entryList({QStringLiteral("*.pmpreset")}, QDir::Files).size() >= 128) {
        status_->setText(tr("预设库已达 128 项，请先删除不需要的预设")); return;
    }
    bool ok = false;
    const QString name = QInputDialog::getText(this, tr("保存效果预设"), tr("名称（最多 80 字符）"), QLineEdit::Normal, {}, &ok);
    if (!ok) return;
    QString error;
    const auto preset = EditPresets::capture(name, photo_, &error);
    if (preset.isEmpty()) { status_->setText(error); return; }
    const QString path = dir.filePath(QUuid::createUuid().toString(QUuid::WithoutBraces) + QStringLiteral(".pmpreset"));
    if (!EditPresets::save(path, preset, &error)) { status_->setText(error); return; }
    refresh();
    for (int row = 0; row < list_->count(); ++row)
        if (list_->item(row)->data(Qt::UserRole).toString() == path) list_->setCurrentRow(row);
    status_->setText(tr("预设已保存"));
}

void PresetPanel::loadFile() {
    const QString path = QFileDialog::getOpenFileName(this, tr("载入并应用效果预设"), EditPresets::directory(), tr("PixelMaster 预设 (*.pmpreset)"));
    if (!path.isEmpty()) applyPath(path);
}

void PresetPanel::deleteSelected() {
    auto *item = list_->currentItem();
    if (!item) return;
    const QFileInfo file(item->data(Qt::UserRole).toString());
    const QString root = QDir(EditPresets::directory()).canonicalPath();
    if (root.isEmpty() || file.isSymLink() || file.dir().canonicalPath() != root || file.suffix() != "pmpreset") {
        status_->setText(tr("只能删除预设库内的预设文件")); return;
    }
    if (QMessageBox::question(this, tr("删除预设"), tr("删除“%1”？").arg(item->text())) != QMessageBox::Yes) return;
    if (!QFile::remove(file.absoluteFilePath())) { status_->setText(tr("无法删除预设文件")); return; }
    refresh();
    status_->setText(tr("预设已删除"));
}
