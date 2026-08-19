#include "PortraitPanel.h"

#include "ResetSlider.h"

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QVBoxLayout>

PortraitPanel::PortraitPanel(QWidget *parent) : QWidget(parent) {
    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(scroll_);
    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(8, 8, 8, 8);
    scroll_->setWidget(container);

    status_ = new QLabel(tr("等待 AI 分析"), container);
    status_->setWordWrap(true);
    layout->addWidget(status_);
    target_ = new QComboBox(container);
    target_->addItem(tr("所有人"), -1);
    layout->addWidget(target_);
    connect(target_, &QComboBox::currentIndexChanged, this, [this](int index) {
        emit targetChanged(target_->itemData(index).toInt());
    });

    const QStringList names = {
        tr("磨皮"), tr("祛斑祛痘"), tr("质感保留"), tr("祛油光"), tr("纹理度"),
        tr("光泽度"), tr("美白"), tr("红润"), tr("面部提亮"), tr("肤色统一")};
    for (int field = 0; field < names.size(); ++field) addSlider(names[field], field);
    {
        const QSignalBlocker blocker(sliders_[2]);
        sliders_[2]->setValue(50);
    }
    auto *reshapeTitle = new QLabel(tr("面部重塑"), container);
    reshapeTitle->setStyleSheet(QStringLiteral("font-weight:600;margin-top:10px;"));
    layout->addWidget(reshapeTitle);
    const QStringList reshapeNames = {
        tr("瘦脸"), tr("小脸"), tr("V 脸"), tr("下巴长短"), tr("尖下巴"),
        tr("大眼"), tr("眼距"), tr("鼻子大小"), tr("嘴巴大小"), tr("嘴宽")};
    for (int field = 0; field < reshapeNames.size(); ++field)
        addReshapeSlider(reshapeNames[field], field);
    layout->addStretch();
}

void PortraitPanel::addSlider(const QString &name, int field) {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    auto *row = new QHBoxLayout;
    auto *label = new QLabel(name, container);
    label->setFixedWidth(72);
    auto *slider = new ResetSlider(Qt::Horizontal, container);
    sliders_[field] = slider;
    row->addWidget(label);
    row->addWidget(slider, 1);
    layout->addLayout(row);
    connect(slider, &QSlider::valueChanged, this,
            [this, field](int value) { emit portraitChanged(field, value); });
}

void PortraitPanel::addReshapeSlider(const QString &name, int field) {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    auto *row = new QHBoxLayout;
    auto *label = new QLabel(name, container);
    label->setFixedWidth(72);
    auto *slider = new ResetSlider(Qt::Horizontal, container);
    slider->setEnabled(false);
    reshapeSliders_[field] = slider;
    row->addWidget(label);
    row->addWidget(slider, 1);
    layout->addLayout(row);
    connect(slider, &QSlider::valueChanged, this,
            [this, field](int value) { emit reshapeChanged(field, value); });
}

void PortraitPanel::setAdjustments(const PmAdjustments &adjustments) {
    const int values[10] = {
        qRound(adjustments.skin_smooth), qRound(adjustments.blemish),
        qRound(adjustments.keep_texture), qRound(adjustments.deoil),
        qRound(adjustments.skin_texture), qRound(adjustments.skin_glow),
        qRound(adjustments.skin_whiten), qRound(adjustments.skin_ruddy),
        qRound(adjustments.face_bright), qRound(adjustments.face_skin_uniform)};
    for (int field = 0; field < 10; ++field) {
        const QSignalBlocker blocker(sliders_[field]);
        sliders_[field]->setValue(qBound(-100, values[field], 100));
    }
    const int reshape[10] = {
        qRound(adjustments.face_slim), qRound(adjustments.face_small),
        qRound(adjustments.v_face), qRound(adjustments.chin_len),
        qRound(adjustments.chin_sharp), qRound(adjustments.eye_size),
        qRound(adjustments.eye_dist), qRound(adjustments.nose_size),
        qRound(adjustments.mouth_size), qRound(adjustments.mouth_width)};
    for (int field = 0; field < 10; ++field) {
        const QSignalBlocker blocker(reshapeSliders_[field]);
        reshapeSliders_[field]->setValue(qBound(-100, reshape[field], 100));
    }
}

void PortraitPanel::setAnalysisState(int faceCount, const QString &status) {
    status_->setText(status);
    const QSignalBlocker blocker(target_);
    const int previous = target_->currentData().toInt();
    target_->clear();
    target_->addItem(tr("所有人"), -1);
    for (int face = 0; face < faceCount; ++face)
        target_->addItem(tr("人脸 %1").arg(face + 1), face);
    const int match = target_->findData(previous);
    target_->setCurrentIndex(match >= 0 ? match : 0);
    for (ResetSlider *slider : reshapeSliders_) slider->setEnabled(faceCount > 0);
}
