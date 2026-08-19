#include "AdjustmentPanel.h"

#include "HistogramWidget.h"
#include "ResetSlider.h"

#include <QFormLayout>
#include <QLabel>
#include <QScrollArea>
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
    layout->addStretch();
}

void AdjustmentPanel::setHistogram(const QImage &image) {
    if (histogram_ != nullptr) {
        histogram_->setImage(image);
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