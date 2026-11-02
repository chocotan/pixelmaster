#include "HslGrid.h"

#include "Theme.h"

#include "ResetSlider.h"

#include <QColor>
#include <QHBoxLayout>
#include <QLabel>
#include <QSignalBlocker>
#include <QTabBar>
#include <QVBoxLayout>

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
    return QColor::fromHsl(wrapped, 255, 128);
}

QString stop(double position, const QColor &color) {
    return QStringLiteral("stop:%1 %2").arg(position).arg(color.name());
}

// Same tinted-groove styling as the global HSL rows in AdjustmentPanel.
QString sliderStyle(int component, int hueDegrees) {
    QStringList stops;
    if (component == 0) {
        for (int step = 0; step <= 4; ++step)
            stops << stop(step / 4.0, hueColor(hueDegrees - 35.0 + step * 17.5));
    } else if (component == 1) {
        stops << stop(0.0, QColor::fromHsl(hueDegrees, 0, 128))
              << stop(1.0, QColor::fromHsl(hueDegrees, 255, 128));
    } else {
        stops << stop(0.0, QColor(Qt::black))
              << stop(0.5, QColor::fromHsl(hueDegrees, 255, 128))
              << stop(1.0, QColor(Qt::white));
    }
    return QStringLiteral(
               "QSlider::groove:horizontal{height:6px;border-radius:3px;"
               "background:qlineargradient(x1:0,y1:0,x2:1,y2:0,%1);}"
               "QSlider::handle:horizontal{width:14px;height:14px;margin:-5px "
               "0;border-radius:7px;background:%2;border:1px solid %3;}"
               "QSlider::sub-page:horizontal{background:transparent;}")
        .arg(stops.join(QLatin1Char(' ')))
        .arg(QLatin1String(Theme::Colors::kText))
        .arg(QLatin1String(Theme::Colors::kLineStrong));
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
        swatch->setFixedSize(16, 16);
        swatch->setStyleSheet(
            QStringLiteral("background:%1;")
                .arg(hueColor(kHues[sector]).name()));
        auto *label = new QLabel(kColorNames[sector], rowWidget);
        label->setObjectName(QStringLiteral("rowLabel"));
        label->setFixedWidth(46);
        auto *valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
        valueLabel->setObjectName(QStringLiteral("hslValue"));
        valueLabel->setFixedWidth(42);
        valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        auto *slider = new ResetSlider(Qt::Horizontal, rowWidget);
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
                    valueLabel->setText(QString::number(value));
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
        valueLabels_[sector]->setText(QString::number(values_[sector][component]));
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
    for (int sector = 0; sector < 8; ++sector) {
        const QSignalBlocker blocker(sliders_[sector]);
        sliders_[sector]->setValue(values_[sector][component]);
        sliders_[sector]->setStyleSheet(sliderStyle(component, kHues[sector]));
        valueLabels_[sector]->setText(QString::number(values_[sector][component]));
    }
}
