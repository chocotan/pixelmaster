#include "HslGrid.h"

#include "Theme.h"

#include "ResetSlider.h"

#include <QColor>
#include <QHBoxLayout>
#include <QLabel>
#include <QSignalBlocker>
#include <QTabBar>
#include <QVBoxLayout>

#include <QStyle>

namespace {
const QStringList kColorNames = {QStringLiteral("红色"), QStringLiteral("橙色"),
                                 QStringLiteral("黄色"), QStringLiteral("绿色"),
                                 QStringLiteral("青色"), QStringLiteral("蓝色"),
                                 QStringLiteral("紫色"), QStringLiteral("洋红")};
// Hue wheel centers (degrees) matching kColorNames and the engine sectors.
constexpr int kHues[8] = {0, 30, 60, 120, 180, 240, 275, 320};

QColor hueColor(double degrees) {
    int wrapped = qRound(degrees) % 360;
    if (wrapped < 0) wrapped += 360;
    return QColor::fromHsl(wrapped, 235, 122);
}

ResetSlider::TrackMode hslTrackMode(int component) {
    if (component == 0) return ResetSlider::TrackMode::HslHue;
    if (component == 1) return ResetSlider::TrackMode::HslSaturation;
    return ResetSlider::TrackMode::HslLuminance;
}

void updateHslValueBadge(QLabel *label, int value) {
    label->setText(QString::number(value));
    const bool mod = (value != 0);
    if (label->property("modified").toBool() != mod) {
        label->setProperty("modified", mod);
        if (auto *style = label->style()) {
            style->unpolish(label);
            style->polish(label);
        }
    }
}
} // namespace

HslGrid::HslGrid(QWidget *parent) : QWidget(parent) {
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(6);

    componentTabs_ = new QTabBar(this);
    componentTabs_->addTab(tr("色相"));
    componentTabs_->addTab(tr("饱和度"));
    componentTabs_->addTab(tr("明亮度"));
    componentTabs_->setExpanding(true);
    layout->addWidget(componentTabs_);

    for (int sector = 0; sector < 8; ++sector) {
        auto *rowWidget = new QWidget(this);
        auto *row = new QHBoxLayout(rowWidget);
        row->setContentsMargins(0, 0, 0, 0);
        row->setSpacing(8);
        auto *swatch = new QLabel(rowWidget);
        swatch->setObjectName(QStringLiteral("hslSwatch"));
        swatch->setFixedSize(14, 14);
        swatch->setStyleSheet(
            QStringLiteral("background:%1;border:1.5px solid #141418;border-radius:7px;")
                .arg(hueColor(kHues[sector]).name()));
        auto *label = new QLabel(kColorNames[sector], rowWidget);
        label->setObjectName(QStringLiteral("rowLabel"));
        label->setFixedWidth(44);
        auto *valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
        valueLabel->setObjectName(QStringLiteral("hslValue"));
        valueLabel->setFixedWidth(44);
        valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        auto *slider = new ResetSlider(Qt::Horizontal, rowWidget);
        slider->setFixedHeight(20);
        slider->setHueDegrees(kHues[sector]);
        row->addWidget(swatch);
        row->addWidget(label);
        row->addWidget(slider, 1);
        row->addWidget(valueLabel);
        layout->addWidget(rowWidget);
        sliders_[sector] = slider;
        valueLabels_[sector] = valueLabel;
        connect(slider, &QSlider::valueChanged, this,
                [this, sector, valueLabel](int value) {
                    const int component = componentTabs_->currentIndex();
                    values_[sector][component] = value;
                    updateHslValueBadge(valueLabel, value);
                    emit changed(sector, component, value);
                });
    }
    connect(componentTabs_, &QTabBar::currentChanged, this,
            &HslGrid::loadComponent);
    loadComponent(0);
}

int HslGrid::value(int sector, int component) const {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) return 0;
    return values_[sector][component];
}

void HslGrid::setValue(int sector, int component, int value) {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) return;
    values_[sector][component] = qBound(-100, value, 100);
    if (component == componentTabs_->currentIndex()) {
        const QSignalBlocker blocker(sliders_[sector]);
        sliders_[sector]->setValue(values_[sector][component]);
        updateHslValueBadge(valueLabels_[sector], values_[sector][component]);
    }
}

void HslGrid::reset() {
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            values_[sector][component] = 0;
    loadComponent(componentTabs_->currentIndex());
}

void HslGrid::loadComponent(int component) {
    if (component < 0 || component >= 3) return;
    const auto mode = hslTrackMode(component);
    for (int sector = 0; sector < 8; ++sector) {
        const QSignalBlocker blocker(sliders_[sector]);
        sliders_[sector]->setValue(values_[sector][component]);
        sliders_[sector]->setTrackMode(mode);
        updateHslValueBadge(valueLabels_[sector], values_[sector][component]);
    }
}
