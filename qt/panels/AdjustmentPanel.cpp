#include "AdjustmentPanel.h"

#include "HistogramWidget.h"
#include "ResetSlider.h"

#include <QComboBox>
#include <QFormLayout>
#include <QLabel>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QVBoxLayout>
#include <QList>

AdjustmentPanel::AdjustmentPanel(QWidget *parent) : QWidget(parent) {
    setFixedWidth(320);
    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    histogram_ = new HistogramWidget(this);
    outer->addWidget(histogram_);
    outer->addWidget(scroll_);
    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(8, 8, 8, 8);
    layout->setSpacing(6);
    scroll_->setWidget(container);
    const QStringList names = {
        tr("曝光"),   tr("对比度"), tr("高光"), tr("阴影"),
        tr("白色"),   tr("黑色"),   tr("色温"), tr("色调"),
        tr("亮度"),   tr("饱和度"), tr("鲜艳度"), tr("纹理"),
        tr("清晰度"), tr("祛雾")};
    int rowIndex = 0;
    for (const QString &name : names) {
        addRow(name, rowIndex++);
    }
    addHslControls();
    layout->addStretch();
}

void AdjustmentPanel::setAdjustments(const PmAdjustments &adjustments) {
    const int values[14] = {
        qRound(adjustments.exposure / 5.0f * 100.0f),
        qRound(adjustments.contrast), qRound(adjustments.highlights),
        qRound(adjustments.shadows), qRound(adjustments.whites),
        qRound(adjustments.blacks),
        adjustments.kelvin == 0.0f
            ? 0
            : qRound((adjustments.kelvin - 2500.0f) / 35.0f - 100.0f),
        qRound(adjustments.tint), qRound(adjustments.brightness),
        qRound(adjustments.saturation), qRound(adjustments.vibrance),
        qRound(adjustments.texture), qRound(adjustments.clarity),
        qRound(adjustments.dehaze)};
    for (int index = 0; index < rows_.size(); ++index) {
        const QSignalBlocker blocker(rows_[index].slider);
        rows_[index].slider->setValue(qBound(-100, values[index], 100));
    }
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            hslValues_[sector][component] =
                qRound(adjustments.hsl[sector * 3 + component]);
    loadHslSector(hslSector_->currentIndex());
}

void AdjustmentPanel::setHistogram(const QImage &image) {
    if (histogram_ != nullptr) {
        histogram_->setImage(image);
    }
}

void AdjustmentPanel::addHslControls() {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    Q_ASSERT(layout != nullptr);

    auto *title = new QLabel(tr("HSL 色相"), container);
    title->setStyleSheet(QStringLiteral("font-weight:600;margin-top:10px;"));
    layout->addWidget(title);
    hslSector_ = new QComboBox(container);
    hslSector_->addItems({tr("红"), tr("橙"), tr("黄"), tr("绿"),
                          tr("青"), tr("蓝"), tr("紫"), tr("洋红")});
    layout->addWidget(hslSector_);

    const QStringList components = {tr("色相"), tr("饱和度"), tr("明度")};
    for (int component = 0; component < 3; ++component) {
        auto *row = new QHBoxLayout;
        auto *label = new QLabel(components[component], container);
        label->setFixedWidth(56);
        hslSliders_[component] = new ResetSlider(Qt::Horizontal, container);
        row->addWidget(label);
        row->addWidget(hslSliders_[component], 1);
        layout->addLayout(row);
        connect(hslSliders_[component], &QSlider::valueChanged, this,
                [this, component](int value) {
                    const int sector = hslSector_->currentIndex();
                    hslValues_[sector][component] = value;
                    emit hslChanged(sector, component, value);
                });
    }
    connect(hslSector_, &QComboBox::currentIndexChanged, this,
            &AdjustmentPanel::loadHslSector);
}

void AdjustmentPanel::loadHslSector(int sector) {
    if (sector < 0 || sector >= 8) {
        return;
    }
    for (int component = 0; component < 3; ++component) {
        const QSignalBlocker blocker(hslSliders_[component]);
        hslSliders_[component]->setValue(hslValues_[sector][component]);
    }
}

void AdjustmentPanel::addRow(const QString &name, int index) {
    auto *container = scroll_->widget();
    Q_ASSERT(container != nullptr);
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    Q_ASSERT(layout != nullptr);
    auto *rowLayout = new QHBoxLayout;
    auto *label = new QLabel(name, container);
    label->setFixedWidth(56);
    auto *slider = new ResetSlider(Qt::Horizontal, container);
    rowLayout->addWidget(label);
    rowLayout->addWidget(slider, 1);
    layout->addLayout(rowLayout);
    connect(slider, &QSlider::valueChanged, this,
            [this, index, name](int value) { emit sliderChanged(index, value, name); });
    rows_.append({name, slider});
}