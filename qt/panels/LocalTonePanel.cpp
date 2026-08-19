#include "LocalTonePanel.h"

#include "ResetSlider.h"

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QVBoxLayout>

LocalTonePanel::LocalTonePanel(QWidget *parent) : QWidget(parent) {
    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(scroll_);
    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(8, 8, 8, 8);
    scroll_->setWidget(container);

    layout->addWidget(new QLabel(tr("区域"), container));
    mask_ = new QComboBox(container);
    mask_->addItems({tr("无蒙版"), tr("全部人物"), tr("背景"), tr("人物 1"),
                     tr("人物 2"), tr("人物 3"), tr("人物 4")});
    layout->addWidget(mask_);
    layout->addWidget(new QLabel(tr("语义区域"), container));
    semantic_ = new QComboBox(container);
    semantic_->addItems({tr("整个人物"), tr("脸部皮肤"), tr("全部皮肤"),
                          tr("服饰"), tr("头发")});
    layout->addWidget(semantic_);
    connect(mask_, &QComboBox::currentIndexChanged, this,
            [this](int value) { emit localChanged(0, value); });
    connect(semantic_, &QComboBox::currentIndexChanged, this,
            [this](int value) { emit localChanged(1, value); });

    const QStringList names = {tr("曝光"), tr("对比度"), tr("亮度"), tr("高光"),
                               tr("阴影"), tr("白色"), tr("黑色"), tr("纹理"),
                               tr("清晰度"), tr("祛雾"), tr("鲜艳度"), tr("饱和度")};
    for (int index = 0; index < names.size(); ++index) addSlider(names[index], index + 2);
    layout->addStretch();
}

void LocalTonePanel::addSlider(const QString &name, int field) {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    auto *row = new QHBoxLayout;
    auto *label = new QLabel(name, container);
    label->setFixedWidth(56);
    auto *slider = new ResetSlider(Qt::Horizontal, container);
    sliders_[field - 2] = slider;
    row->addWidget(label);
    row->addWidget(slider, 1);
    layout->addLayout(row);
    connect(slider, &QSlider::valueChanged, this,
            [this, field](int value) { emit localChanged(field, value); });
}

void LocalTonePanel::setAdjustments(const PmAdjustments &adjustments) {
    const QSignalBlocker maskBlocker(mask_);
    const QSignalBlocker semanticBlocker(semantic_);
    mask_->setCurrentIndex(qBound(0, qRound(adjustments.lt_mask), 6));
    semantic_->setCurrentIndex(qBound(0, qRound(adjustments.lt_semantic), 4));
    const int values[12] = {
        qRound(adjustments.lt_exposure / 5.0f * 100.0f),
        qRound(adjustments.lt_contrast), qRound(adjustments.lt_brightness),
        qRound(adjustments.lt_highlights), qRound(adjustments.lt_shadows),
        qRound(adjustments.lt_whites), qRound(adjustments.lt_blacks),
        qRound(adjustments.lt_texture), qRound(adjustments.lt_clarity),
        qRound(adjustments.lt_dehaze), qRound(adjustments.lt_vibrance),
        qRound(adjustments.lt_saturation)};
    for (int index = 0; index < 12; ++index) {
        const QSignalBlocker blocker(sliders_[index]);
        sliders_[index]->setValue(qBound(-100, values[index], 100));
    }
}

void LocalTonePanel::setPersonCount(int count) {
    for (int person = 0; person < 4; ++person)
        mask_->setItemData(person + 3, person < count ? QVariant() : 0, Qt::UserRole - 1);
}
