#include "AdjustmentPanel.h"

#include "CurveWidget.h"
#include "HistogramWidget.h"
#include "ResetSlider.h"

#include <QColor>
#include <QComboBox>
#include <QCoreApplication>
#include <QEvent>
#include <QHBoxLayout>
#include <QLabel>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QTabBar>
#include <QToolButton>
#include <QVBoxLayout>

namespace {
// Field indices are shared with MainWindow::kAdjustmentKeys and
// CanvasPanel::Field*; visual order below must not change them.
constexpr int kFieldExposure = 0;
constexpr int kFieldContrast = 1;
constexpr int kFieldHighlights = 2;
constexpr int kFieldShadows = 3;
constexpr int kFieldWhites = 4;
constexpr int kFieldBlacks = 5;
constexpr int kFieldKelvin = 6;
constexpr int kFieldTint = 7;
constexpr int kFieldBrightness = 8;
constexpr int kFieldSaturation = 9;
constexpr int kFieldVibrance = 10;
constexpr int kFieldTexture = 11;
constexpr int kFieldClarity = 12;
constexpr int kFieldDehaze = 13;

// Slider -100..100 maps onto 2500..9500 K; 0 is the as-shot sentinel.
int kelvinForSlider(int value) { return 2500 + (value + 100) * 35; }

const QStringList kHslColors = {QStringLiteral("红色"), QStringLiteral("橙色"),
                                QStringLiteral("黄色"), QStringLiteral("绿色"),
                                QStringLiteral("青色"), QStringLiteral("蓝色"),
                                QStringLiteral("紫色"), QStringLiteral("洋红")};
// Hue wheel centers (degrees) matching kHslColors and the engine sectors.
constexpr int kHslHues[8] = {0, 30, 60, 120, 180, 240, 275, 320};

QString gradientStop(double position, const QColor &color) {
    return QStringLiteral("stop:%1 %2")
        .arg(position)
        .arg(color.name());
}

QColor hueColor(double degrees) {
    int wrapped = qRound(degrees) % 360;
    if (wrapped < 0) wrapped += 360;
    return QColor::fromHsl(wrapped, 255, 128);
}

// Lightroom-style tinted groove: the hue tab previews where the row's hue
// lands across the slider range (engine caps the shift at +/-35 degrees),
// saturation is a grey-to-pure ramp, lightness a black-color-white ramp.
QString hslSliderStyle(int component, int hueDegrees) {
    QStringList stops;
    if (component == 0) {
        for (int step = 0; step <= 4; ++step)
            stops << gradientStop(step / 4.0,
                                  hueColor(hueDegrees - 35.0 + step * 17.5));
    } else if (component == 1) {
        stops << gradientStop(0.0, QColor::fromHsl(hueDegrees, 0, 128))
              << gradientStop(1.0, QColor::fromHsl(hueDegrees, 255, 128));
    } else {
        stops << gradientStop(0.0, QColor(Qt::black))
              << gradientStop(0.5, QColor::fromHsl(hueDegrees, 255, 128))
              << gradientStop(1.0, QColor(Qt::white));
    }
    return QStringLiteral(
               "QSlider::groove:horizontal{height:6px;border-radius:3px;"
               "background:qlineargradient(x1:0,y1:0,x2:1,y2:0,%1);}"
               "QSlider::handle:horizontal{width:14px;height:14px;margin:-5px "
               "0;border-radius:7px;background:#f0f0f0;border:1px solid #666;}"
               "QSlider::sub-page:horizontal{background:transparent;}")
        .arg(stops.join(QLatin1Char(' ')));
}
} // namespace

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

    addGroupHeader(tr("白平衡"), [this] {
        kelvinRow_->slider->setValue(0);
        tintRow_->slider->setValue(0);
        const QSignalBlocker blocker(wbPreset_);
        wbPreset_->setCurrentIndex(0);
    });
    addWhiteBalanceControls();

    static const struct {
        const char *name;
        int field;
    } kToneRows[] = {
        {"曝光", kFieldExposure},   {"对比度", kFieldContrast},
        {"亮度", kFieldBrightness}, {"高光", kFieldHighlights},
        {"阴影", kFieldShadows},    {"白色", kFieldWhites},
        {"黑色", kFieldBlacks},     {"纹理", kFieldTexture},
        {"清晰度", kFieldClarity},  {"去雾", kFieldDehaze},
        {"鲜艳度", kFieldVibrance}, {"饱和度", kFieldSaturation},
    };
    addGroupHeader(tr("影调"), [this] {
        for (int field : {kFieldExposure, kFieldContrast, kFieldBrightness,
                          kFieldHighlights, kFieldShadows, kFieldWhites,
                          kFieldBlacks, kFieldTexture, kFieldClarity,
                          kFieldDehaze, kFieldVibrance, kFieldSaturation}) {
            rows_[field].slider->setValue(0);
        }
    });
    for (const auto &row : kToneRows) {
        addRow(tr(row.name), row.field);
    }

    addGroupHeader(tr("曲线"), [this] {
        const QVector<QPointF> linear{{0.0, 0.0}, {1.0, 1.0}};
        for (int channel = 0; channel < 4; ++channel) {
            curve_->setPoints(channel, linear);
            emit curveChanged(channel, linear);
        }
    });
    addCurveControls();

    addHslControls();
    layout->addStretch();
}

void AdjustmentPanel::addGroupHeader(const QString &title,
                                     std::function<void()> reset,
                                     QWidget *headerExtra) {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    Q_ASSERT(layout != nullptr);

    const int groupIndex = groups_.size();
    groups_.append(Group{});

    auto *header = new QWidget(container);
    auto *row = new QHBoxLayout(header);
    row->setContentsMargins(0, 6, 0, 0);
    auto *toggle = new QToolButton(header);
    toggle->setText(QStringLiteral("▾"));
    toggle->setCheckable(true);
    toggle->setChecked(true);
    toggle->setStyleSheet(QStringLiteral("QToolButton{border:none;}"));
    auto *label = new QLabel(title, header);
    label->setStyleSheet(QStringLiteral("font-weight:600;"));
    row->addWidget(toggle);
    row->addWidget(label);
    row->addStretch();
    if (headerExtra != nullptr) {
        row->addWidget(headerExtra);
    }
    auto *resetButton = new QToolButton(header);
    resetButton->setText(QStringLiteral("⟲"));
    resetButton->setToolTip(tr("重置 %1").arg(title));
    resetButton->setStyleSheet(QStringLiteral("QToolButton{border:none;}"));
    row->addWidget(resetButton);
    layout->addWidget(header);

    connect(toggle, &QToolButton::toggled, this, [this, groupIndex, toggle](bool expanded) {
        toggle->setText(expanded ? QStringLiteral("▾") : QStringLiteral("▸"));
        for (QWidget *member : groups_[groupIndex].members) {
            member->setVisible(expanded && !rawOnlyMembers_.contains(member));
        }
    });
    connect(resetButton, &QToolButton::clicked, this,
            [reset = std::move(reset)] { reset(); });
}

void AdjustmentPanel::addGroupMember(QWidget *widget) {
    Q_ASSERT(!groups_.isEmpty());
    groups_.last().members.append(widget);
}

bool AdjustmentPanel::eventFilter(QObject *watched, QEvent *event) {
    if ((watched == wbPreset_ || watched == hslComponent_) &&
        event->type() == QEvent::Wheel) {
        QCoreApplication::sendEvent(scroll_->viewport(), event);
        return true;
    }
    return QWidget::eventFilter(watched, event);
}

void AdjustmentPanel::setRawSource(bool raw) {
    for (QWidget *member : rawOnlyMembers_) {
        member->setVisible(raw);
    }
}

void AdjustmentPanel::setAsShotWhiteBalance(float kelvin, float tint) {
    asShotKelvin_ = kelvin;
    asShotTint_ = tint;
    if (kelvinRow_ != nullptr && kelvinRow_->slider->value() == 0) {
        updateRowValue(*kelvinRow_, 0);
    }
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
    for (int field = 0; field < 14; ++field) {
        Row &row = rows_[field];
        const int value = qBound(-100, values[field], 100);
        const QSignalBlocker blocker(row.slider);
        row.slider->setValue(value);
        updateRowValue(row, value);
    }
    {
        const QSignalBlocker blocker(wbPreset_);
        wbPreset_->setCurrentIndex(adjustments.kelvin == 0.0f &&
                                           adjustments.tint == 0.0f
                                       ? 0
                                       : 1);
    }
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            hslValues_[sector][component] =
                qRound(adjustments.hsl[sector * 3 + component]);
    loadHslComponent(hslComponent_->currentIndex());
}

void AdjustmentPanel::setHistogram(const QImage &image) {
    if (histogram_ != nullptr) {
        histogram_->setImage(image);
    }
}

void AdjustmentPanel::setCurveHistogram(const QImage &image) {
    if (curve_ != nullptr) {
        curve_->setHistogramImage(image);
    }
}

void AdjustmentPanel::addWhiteBalanceControls() {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    Q_ASSERT(layout != nullptr);

    auto *presetWidget = new QWidget(container);
    auto *presetRow = new QHBoxLayout(presetWidget);
    presetRow->setContentsMargins(0, 0, 0, 0);
    auto *presetLabel = new QLabel(tr("白平衡"), presetWidget);
    presetLabel->setFixedWidth(56);
    wbPreset_ = new QComboBox(presetWidget);
    wbPreset_->addItems({tr("原设置"), tr("自定义")});
    wbPreset_->setFocusPolicy(Qt::ClickFocus);
    wbPreset_->installEventFilter(this);
    presetRow->addWidget(presetLabel);
    presetRow->addWidget(wbPreset_, 1);
    layout->addWidget(presetWidget);
    addGroupMember(presetWidget);
    rawOnlyMembers_.append(presetWidget);
    connect(wbPreset_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (index == 0 && kelvinRow_ != nullptr && tintRow_ != nullptr) {
            // 原设置: back to as-shot temperature and neutral tint.
            kelvinRow_->slider->setValue(0);
            tintRow_->slider->setValue(0);
        }
    });

    kelvinRow_ = addRow(tr("色温"), kFieldKelvin);
    tintRow_ = addRow(tr("色调"), kFieldTint);
    rawOnlyMembers_.append(kelvinRow_->container);
    kelvinRow_->container->setVisible(false); // until a RAW source arrives
    presetWidget->setVisible(false);
}

AdjustmentPanel::Row *AdjustmentPanel::addRow(const QString &name, int field) {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    Q_ASSERT(layout != nullptr);

    auto *rowWidget = new QWidget(container);
    auto *rowLayout = new QHBoxLayout(rowWidget);
    rowLayout->setContentsMargins(0, 0, 0, 0);
    auto *label = new QLabel(name, rowWidget);
    label->setFixedWidth(56);
    auto *valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
    valueLabel->setFixedWidth(44);
    valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    auto *slider = new ResetSlider(Qt::Horizontal, rowWidget);
    rowLayout->addWidget(label);
    rowLayout->addWidget(valueLabel);
    rowLayout->addWidget(slider, 1);
    layout->addWidget(rowWidget);
    addGroupMember(rowWidget);

    Row *row = &rows_[field];
    row->field = field;
    row->name = name;
    row->container = rowWidget;
    row->slider = slider;
    row->value = valueLabel;
    updateRowValue(*row, 0);
    connect(slider, &QSlider::valueChanged, this, [this, row](int value) {
        updateRowValue(*row, value);
        if ((row->field == kFieldKelvin || row->field == kFieldTint) &&
            wbPreset_ != nullptr && value != 0) {
            const QSignalBlocker blocker(wbPreset_);
            wbPreset_->setCurrentIndex(1);
        }
        emit sliderChanged(row->field, value, row->name);
    });
    return row;
}

void AdjustmentPanel::updateRowValue(Row &row, int value) {
    if (row.field == kFieldKelvin) {
        // Slider 0 is the as-shot sentinel: show the camera value when the
        // decoder provided one instead of a bare "as shot" label.
        row.value->setText(value == 0
                               ? (asShotKelvin_ > 0.0f
                                      ? QString::number(qRound(asShotKelvin_))
                                      : tr("原设置"))
                               : QString::number(kelvinForSlider(value)));
    } else {
        row.value->setText(QString::number(value));
    }
}

void AdjustmentPanel::addCurveControls() {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    Q_ASSERT(layout != nullptr);

    auto *channelWidget = new QWidget(container);
    auto *channelRow = new QHBoxLayout(channelWidget);
    channelRow->setContentsMargins(0, 0, 0, 0);
    const QStringList names = {tr("RGB"), tr("红"), tr("绿"), tr("蓝")};
    const QStringList colors = {QStringLiteral("#e6e6e6"), QStringLiteral("#ef4444"),
                                QStringLiteral("#22c55e"), QStringLiteral("#3b82f6")};
    for (int channel = 0; channel < 4; ++channel) {
        auto *button = new QToolButton(channelWidget);
        button->setText(names[channel]);
        button->setCheckable(true);
        button->setAutoExclusive(true);
        button->setStyleSheet(QStringLiteral(
            "QToolButton{border:1px solid #555;border-radius:10px;padding:2px "
            "10px;color:#aaaaaa;background:transparent;}"
            "QToolButton:checked{background:%1;border-color:%1;color:#16181d;"
            "font-weight:600;}")
                                  .arg(colors[channel]));
        channelRow->addWidget(button);
        connect(button, &QToolButton::clicked, this,
                [this, channel] { curve_->setChannel(channel); });
        if (channel == 0) button->setChecked(true);
    }
    channelRow->addStretch();
    layout->addWidget(channelWidget);
    addGroupMember(channelWidget);

    curve_ = new CurveWidget(container);
    layout->addWidget(curve_);
    addGroupMember(curve_);
    connect(curve_, &CurveWidget::pointsChanged, this,
            &AdjustmentPanel::curveChanged);
}

void AdjustmentPanel::setCurvePoints(int channel,
                                     const QVector<QPointF> &points) {
    if (curve_ != nullptr) {
        curve_->setPoints(channel, points);
    }
}

QVector<QPointF> AdjustmentPanel::curvePoints(int channel) const {
    return curve_ != nullptr ? curve_->points(channel) : QVector<QPointF>();
}

void AdjustmentPanel::addHslControls() {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    Q_ASSERT(layout != nullptr);

    hslTarget_ = new QToolButton(container);
    hslTarget_->setText(QStringLiteral("◎"));
    hslTarget_->setCheckable(true);
    hslTarget_->setToolTip(tr("靶向调整：按住画面上拖动直接调整 HSL"));
    connect(hslTarget_, &QToolButton::toggled, this,
            &AdjustmentPanel::hslTargetToggled);

    addGroupHeader(tr("HSL"),
                   [this] {
                       for (int sector = 0; sector < 8; ++sector) {
                           for (int component = 0; component < 3; ++component) {
                               if (hslValues_[sector][component] != 0) {
                                   hslValues_[sector][component] = 0;
                                   emit hslChanged(sector, component, 0);
                               }
                           }
                       }
                       loadHslComponent(hslComponent());
                   },
                   hslTarget_);

    hslComponent_ = new QTabBar(container);
    hslComponent_->addTab(tr("色相"));
    hslComponent_->addTab(tr("饱和度"));
    hslComponent_->addTab(tr("明亮度"));
    hslComponent_->setExpanding(true);
    hslComponent_->installEventFilter(this);
    layout->addWidget(hslComponent_);
    addGroupMember(hslComponent_);

    for (int sector = 0; sector < 8; ++sector) {
        auto *rowWidget = new QWidget(container);
        auto *rowLayout = new QHBoxLayout(rowWidget);
        rowLayout->setContentsMargins(0, 0, 0, 0);
        auto *label = new QLabel(kHslColors[sector], rowWidget);
        label->setFixedWidth(56);
        auto *valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
        valueLabel->setFixedWidth(44);
        valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        auto *slider = new ResetSlider(Qt::Horizontal, rowWidget);
        rowLayout->addWidget(label);
        rowLayout->addWidget(valueLabel);
        rowLayout->addWidget(slider, 1);
        layout->addWidget(rowWidget);
        addGroupMember(rowWidget);
        hslSliders_[sector] = slider;
        hslValueLabels_[sector] = valueLabel;
        connect(slider, &QSlider::valueChanged, this,
                [this, sector, valueLabel](int value) {
                    const int component = hslComponent_->currentIndex();
                    hslValues_[sector][component] = value;
                    valueLabel->setText(QString::number(value));
                    emit hslChanged(sector, component, value);
                });
    }
    connect(hslComponent_, &QTabBar::currentChanged, this,
            &AdjustmentPanel::loadHslComponent);
    loadHslComponent(0);
}

int AdjustmentPanel::hslComponent() const {
    return hslComponent_ != nullptr ? hslComponent_->currentIndex() : 0;
}

int AdjustmentPanel::hslValue(int sector, int component) const {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) return 0;
    return hslValues_[sector][component];
}

void AdjustmentPanel::setHslValue(int sector, int component, int value) {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) return;
    hslValues_[sector][component] = value;
    if (component == hslComponent()) {
        const QSignalBlocker blocker(hslSliders_[sector]);
        hslSliders_[sector]->setValue(value);
        hslValueLabels_[sector]->setText(QString::number(value));
    }
}

void AdjustmentPanel::loadHslComponent(int component) {
    if (component < 0 || component >= 3) {
        return;
    }
    for (int sector = 0; sector < 8; ++sector) {
        const QSignalBlocker blocker(hslSliders_[sector]);
        const int value = hslValues_[sector][component];
        hslSliders_[sector]->setValue(value);
        hslSliders_[sector]->setStyleSheet(
            hslSliderStyle(component, kHslHues[sector]));
        hslValueLabels_[sector]->setText(QString::number(value));
    }
}
