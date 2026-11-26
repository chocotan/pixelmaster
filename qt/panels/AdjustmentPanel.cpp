#include "AdjustmentPanel.h"

#include "Theme.h"

#include "CurveWidget.h"
#include "ResetSlider.h"
#include "ToolGroup.h"

#include <QColor>
#include <QComboBox>
#include <QCoreApplication>
#include <QEvent>
#include <QHBoxLayout>
#include <QLabel>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QStyle>
#include <QTabBar>
#include <QToolButton>
#include <QVBoxLayout>

#include <cmath>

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

void updateHslBadge(QLabel *label, int value) {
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

AdjustmentPanel::AdjustmentPanel(QWidget *parent) : QWidget(parent) {
    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(scroll_);
    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(0, 4, 0, 8);
    layout->setSpacing(2);
    scroll_->setWidget(container);

    addGroup(tr("白平衡"), [this] {
        kelvinRow_->slider->setValue(0);
        tintRow_->slider->setValue(0);
        const QSignalBlocker blocker(wbPreset_);
        wbPreset_->setCurrentIndex(0);
    }, [this] {
        return kelvinRow_ != nullptr && tintRow_ != nullptr &&
               (kelvinRow_->slider->value() != 0 || tintRow_->slider->value() != 0 ||
                (wbPreset_ != nullptr && wbPreset_->currentIndex() != 0));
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
    addGroup(tr("影调与细节"), [this] {
        for (int field : {kFieldExposure, kFieldContrast, kFieldBrightness,
                          kFieldHighlights, kFieldShadows, kFieldWhites,
                          kFieldBlacks, kFieldTexture, kFieldClarity,
                          kFieldDehaze, kFieldVibrance, kFieldSaturation}) {
            rows_[field].slider->setValue(0);
        }
    }, [this] {
        for (int field : {kFieldExposure, kFieldContrast, kFieldBrightness,
                          kFieldHighlights, kFieldShadows, kFieldWhites,
                          kFieldBlacks, kFieldTexture, kFieldClarity,
                          kFieldDehaze, kFieldVibrance, kFieldSaturation}) {
            if (rows_[field].slider != nullptr && rows_[field].slider->value() != 0)
                return true;
        }
        return false;
    });
    for (const auto &row : kToneRows) {
        if (row.field == kFieldTexture) {
            auto *sub = new QLabel(tr("质感与去雾"), scroll_->widget());
            sub->setObjectName(QStringLiteral("subSectionCaption"));
            currentBody_->addWidget(sub);
        } else if (row.field == kFieldVibrance) {
            auto *sub = new QLabel(tr("色彩饱和"), scroll_->widget());
            sub->setObjectName(QStringLiteral("subSectionCaption"));
            currentBody_->addWidget(sub);
        }
        Row *created = addRow(tr(row.name), row.field);
        if (row.field == kFieldVibrance) {
            created->slider->setTrackMode(ResetSlider::TrackMode::Vibrance);
        } else if (row.field == kFieldSaturation) {
            created->slider->setTrackMode(ResetSlider::TrackMode::Saturation);
        }
    }

    addGroup(tr("色调与参数曲线"), [this] {
        const QVector<QPointF> linear{{0.0, 0.0}, {1.0, 1.0}};
        for (int channel = 0; channel < 4; ++channel) {
            curve_->setPoints(channel, linear);
            emit curveChanged(channel, linear);
        }
        for (const auto &spec : kExtendedAdjustmentControls) {
            if (spec.group == 2 && rows_[spec.field].slider != nullptr)
                rows_[spec.field].slider->setValue(spec.default_value);
        }
    }, [this] {
        if (curve_ != nullptr) {
            const QVector<QPointF> linear{{0.0, 0.0}, {1.0, 1.0}};
            for (int channel = 0; channel < 4; ++channel) {
                if (curve_->points(channel) != linear) return true;
            }
        }
        for (const auto &spec : kExtendedAdjustmentControls) {
            if (spec.group == 2 && rows_[spec.field].slider != nullptr &&
                rows_[spec.field].slider->value() != spec.default_value)
                return true;
        }
        return false;
    });
    addCurveControls();
    for (const auto &spec : kExtendedAdjustmentControls) {
        if (spec.group != 2) continue;
        Row *created = addRow(tr(spec.label), spec.field);
        created->slider->setRange(spec.minimum, spec.maximum);
        created->slider->setDefaultValue(spec.default_value);
        created->slider->setValue(spec.default_value);
    }

    addHslControls();

    auto addExtendedGroup = [this](int groupId, const QString &title) {
        addGroup(title, [this, groupId] {
            for (const auto &spec : kExtendedAdjustmentControls) {
                if (spec.group == groupId && rows_[spec.field].slider != nullptr)
                    rows_[spec.field].slider->setValue(spec.default_value);
            }
        }, [this, groupId] {
            for (const auto &spec : kExtendedAdjustmentControls) {
                if (spec.group == groupId && rows_[spec.field].slider != nullptr &&
                    rows_[spec.field].slider->value() != spec.default_value)
                    return true;
            }
            return false;
        });
        for (const auto &spec : kExtendedAdjustmentControls) {
            if (spec.group != groupId) continue;
            Row *created = addRow(tr(spec.label), spec.field);
            created->slider->setRange(spec.minimum, spec.maximum);
            created->slider->setDefaultValue(spec.default_value);
            created->slider->setValue(spec.default_value);
        }
    };
    addExtendedGroup(3, tr("黑白混色"));
    addExtendedGroup(4, tr("色彩分级"));
    addExtendedGroup(1, tr("锐化与降噪"));
    addExtendedGroup(0, tr("效果与胶片"));
    addExtendedGroup(5, tr("相机校准"));
    addExtendedGroup(6, tr("镜头与透视校正"));

    layout->addStretch();

    // Reset buttons appear only while their group has modifications.
    connect(this, &AdjustmentPanel::sliderChanged, this,
            [this](int, int, const QString &) { refreshResetButtons(); });
    connect(this, &AdjustmentPanel::curveChanged, this,
            [this](int, const QVector<QPointF> &) { refreshResetButtons(); });
    connect(this, &AdjustmentPanel::hslChanged, this,
            [this](int, int, int) { refreshResetButtons(); });
    refreshResetButtons();
}

void AdjustmentPanel::refreshResetButtons() {
    for (ToolGroup *group : groups_) group->refreshReset();
}

ToolGroup *AdjustmentPanel::addGroup(const QString &title,
                                     std::function<void()> reset,
                                     std::function<bool()> isModified,
                                     QWidget *headerExtra) {
    Q_ASSERT(scroll_->widget() != nullptr);
    auto *layout = qobject_cast<QVBoxLayout *>(scroll_->widget()->layout());
    Q_ASSERT(layout != nullptr);
    auto *group = new ToolGroup(title, scroll_->widget());
    group->setResetCallback(std::move(reset));
    group->setModifiedCallback(std::move(isModified));
    if (headerExtra != nullptr) group->addHeaderExtra(headerExtra);
    layout->addWidget(group);
    groups_.append(group);
    currentBody_ = group->body();
    return group;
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
    if (wbPreset_ != nullptr) wbPreset_->parentWidget()->setVisible(raw);
    if (kelvinRow_ != nullptr) kelvinRow_->container->setVisible(true);
    if (tintRow_ != nullptr) tintRow_->container->setVisible(true);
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
    for (const auto &spec : kExtendedAdjustmentControls) {
        Row &row = rows_[spec.field];
        if (row.slider == nullptr) continue;
        const int raw = qRound(readExtendedAdjustment(adjustments, spec) * spec.scale);
        const int value = qBound(spec.minimum, raw, spec.maximum);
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
    refreshResetButtons();
}

void AdjustmentPanel::setCurveHistogram(const QImage &image) {
    if (curve_ != nullptr) {
        curve_->setHistogramImage(image);
    }
}

void AdjustmentPanel::addWhiteBalanceControls() {
    Q_ASSERT(currentBody_ != nullptr);

    auto *presetWidget = new QWidget;
    auto *presetRow = new QHBoxLayout(presetWidget);
    presetRow->setContentsMargins(0, 0, 0, 0);
    presetRow->setSpacing(9);
    auto *presetLabel = new QLabel(tr("白平衡"), presetWidget);
    presetLabel->setObjectName(QStringLiteral("rowLabel"));
    presetLabel->setFixedWidth(76);
    wbPreset_ = new QComboBox(presetWidget);
    wbPreset_->addItems({tr("原照设置"), tr("自定义")});
    wbPreset_->setFocusPolicy(Qt::ClickFocus);
    wbPreset_->installEventFilter(this);
    presetRow->addWidget(presetLabel);
    presetRow->addWidget(wbPreset_, 1);
    currentBody_->addWidget(presetWidget);
    connect(wbPreset_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (index == 0 && kelvinRow_ != nullptr && tintRow_ != nullptr) {
            // 原照设置: back to as-shot temperature and neutral tint.
            kelvinRow_->slider->setValue(0);
            tintRow_->slider->setValue(0);
        }
    });

    kelvinRow_ = addRow(tr("色温"), kFieldKelvin);
    kelvinRow_->slider->setTrackMode(ResetSlider::TrackMode::Kelvin);
    tintRow_ = addRow(tr("色调"), kFieldTint);
    tintRow_->slider->setTrackMode(ResetSlider::TrackMode::Tint);
    presetWidget->setVisible(false); // shown for RAW sources
}

AdjustmentPanel::Row *AdjustmentPanel::addRow(const QString &name, int field) {
    Q_ASSERT(currentBody_ != nullptr);

    auto *rowWidget = new QWidget;
    auto *rowLayout = new QHBoxLayout(rowWidget);
    rowLayout->setContentsMargins(0, 0, 0, 0);
    rowLayout->setSpacing(8);
    auto *label = new QLabel(name, rowWidget);
    label->setObjectName(QStringLiteral("rowLabel"));
    label->setFixedWidth(68);
    auto *slider = new ResetSlider(Qt::Horizontal, rowWidget);
    auto *valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
    valueLabel->setObjectName(QStringLiteral("valueOutput"));
    valueLabel->setFixedWidth(54);
    valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    rowLayout->addWidget(label);
    rowLayout->addWidget(slider, 1);
    rowLayout->addWidget(valueLabel);
    currentBody_->addWidget(rowWidget);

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
    int defaultValue = 0;
    float scale = 1.0f;
    if (row.field >= kBaseAdjustmentCount && row.field < kTotalAdjustmentFields) {
        const auto &spec = kExtendedAdjustmentControls[size_t(row.field - kBaseAdjustmentCount)];
        defaultValue = spec.default_value;
        scale = spec.scale;
    }
    const bool mod = (value != defaultValue);
    if (row.value->property("modified").toBool() != mod) {
        row.value->setProperty("modified", mod);
        row.value->style()->unpolish(row.value);
        row.value->style()->polish(row.value);
    }
    if (row.field == kFieldKelvin) {
        // Slider 0 is the as-shot sentinel: show the camera value when the
        // decoder provided one instead of a bare "as shot" label.
        row.value->setText(value == 0
                               ? (asShotKelvin_ > 0.0f
                                      ? tr("%1 K").arg(qRound(asShotKelvin_))
                                      : tr("原设置"))
                               : tr("%1 K").arg(kelvinForSlider(value)));
    } else if (row.field == kFieldExposure) {
        // Exposure shows EV stops like the prototype (+0.36).
        const double ev = value / 100.0 * 5.0;
        row.value->setText(ev == 0.0 ? QStringLiteral("0")
                                     : QStringLiteral("%1%2")
                                           .arg(ev > 0 ? QLatin1Char('+')
                                                       : QLatin1Char('-'))
                                           .arg(std::abs(ev), 0, 'f', 2));
    } else if (scale > 1.0f) {
        row.value->setText(QString::number(double(value) / double(scale), 'f', 2));
    } else {
        row.value->setText(value == 0 ? QStringLiteral("0")
                                      : QStringLiteral("%1%2")
                                            .arg(value > 0 ? QLatin1Char('+')
                                                           : QLatin1Char('-'))
                                            .arg(std::abs(value)));
    }
}

void AdjustmentPanel::addCurveControls() {
    Q_ASSERT(currentBody_ != nullptr);

    auto *channelWidget = new QWidget;
    auto *channelRow = new QHBoxLayout(channelWidget);
    channelRow->setContentsMargins(0, 0, 0, 4);
    channelRow->setSpacing(4);
    const QStringList names = {tr("RGB"), tr("红"), tr("绿"), tr("蓝")};
    for (int channel = 0; channel < 4; ++channel) {
        auto *button = new QToolButton(channelWidget);
        button->setObjectName(QStringLiteral("curveChannel"));
        button->setText(names[channel]);
        button->setCheckable(true);
        button->setAutoExclusive(true);
        button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        channelRow->addWidget(button);
        connect(button, &QToolButton::clicked, this,
                [this, channel] { curve_->setChannel(channel); });
        if (channel == 0) button->setChecked(true);
    }
    currentBody_->addWidget(channelWidget);

    curve_ = new CurveWidget;
    currentBody_->addWidget(curve_);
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
    hslTarget_ = new QToolButton;
    hslTarget_->setObjectName(QStringLiteral("chip"));
    hslTarget_->setText(QStringLiteral("◎"));
    hslTarget_->setCheckable(true);
    hslTarget_->setToolTip(tr("靶向调整：按住画面上拖动直接调整 HSL"));
    connect(hslTarget_, &QToolButton::toggled, this,
            &AdjustmentPanel::hslTargetToggled);

    addGroup(tr("HSL"),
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
             [this] {
                 for (int sector = 0; sector < 8; ++sector)
                     for (int component = 0; component < 3; ++component)
                         if (hslValues_[sector][component] != 0) return true;
                 return false;
             },
             hslTarget_);

    hslComponent_ = new QTabBar;
    hslComponent_->addTab(tr("色相"));
    hslComponent_->addTab(tr("饱和度"));
    hslComponent_->addTab(tr("明亮度"));
    hslComponent_->setExpanding(true);
    hslComponent_->installEventFilter(this);
    currentBody_->addWidget(hslComponent_);

    for (int sector = 0; sector < 8; ++sector) {
        auto *rowWidget = new QWidget;
        auto *rowLayout = new QHBoxLayout(rowWidget);
        rowLayout->setContentsMargins(0, 0, 0, 0);
        rowLayout->setSpacing(8);
        auto *swatch = new QLabel(rowWidget);
        swatch->setObjectName(QStringLiteral("hslSwatch"));
        swatch->setFixedSize(14, 14);
        swatch->setStyleSheet(
            QStringLiteral("background:%1;border:1.5px solid #141418;border-radius:7px;")
                .arg(hueColor(kHslHues[sector]).name()));
        auto *label = new QLabel(kHslColors[sector], rowWidget);
        label->setObjectName(QStringLiteral("rowLabel"));
        label->setFixedWidth(44);
        auto *slider = new ResetSlider(Qt::Horizontal, rowWidget);
        slider->setFixedHeight(20);
        slider->setHueDegrees(kHslHues[sector]);
        auto *valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
        valueLabel->setObjectName(QStringLiteral("hslValue"));
        valueLabel->setFixedWidth(44);
        valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        rowLayout->addWidget(swatch);
        rowLayout->addWidget(label);
        rowLayout->addWidget(slider, 1);
        rowLayout->addWidget(valueLabel);
        currentBody_->addWidget(rowWidget);
        hslSliders_[sector] = slider;
        hslValueLabels_[sector] = valueLabel;
        connect(slider, &QSlider::valueChanged, this,
                [this, sector, valueLabel](int value) {
                    const int component = hslComponent_->currentIndex();
                    hslValues_[sector][component] = value;
                    updateHslBadge(valueLabel, value);
                    emit hslChanged(sector, component, value);
                });
    }
    connect(hslComponent_, &QTabBar::currentChanged, this,
            &AdjustmentPanel::loadHslComponent);
    loadHslComponent(0);
}

void AdjustmentPanel::setFieldValue(int field, int value) {
    if (field < 0 || field >= kTotalAdjustmentFields || rows_[field].slider == nullptr) return;
    Row &row = rows_[field];
    const int clamped = qBound(row.slider->minimum(), value, row.slider->maximum());
    const QSignalBlocker blocker(row.slider);
    row.slider->setValue(clamped);
    updateRowValue(row, clamped);
    if (field == 6 && wbPreset_ != nullptr) {
        const QSignalBlocker wbBlocker(wbPreset_);
        wbPreset_->setCurrentIndex(clamped == 0 && (tintRow_ == nullptr || tintRow_->slider->value() == 0) ? 0 : 1);
    }
    refreshResetButtons();
}

float AdjustmentPanel::effectiveKelvin() const {
    if (kelvinRow_ != nullptr && kelvinRow_->slider != nullptr && kelvinRow_->slider->value() != 0) {
        return 2500.0f + (kelvinRow_->slider->value() + 100.0f) * 35.0f;
    }
    return asShotKelvin_ > 0.0f ? asShotKelvin_ : 6500.0f;
}

void AdjustmentPanel::setHslTargetChecked(bool checked) {
    if (hslTarget_ != nullptr) hslTarget_->setChecked(checked);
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
        updateHslBadge(hslValueLabels_[sector], value);
    }
    refreshResetButtons();
}

void AdjustmentPanel::loadHslComponent(int component) {
    if (component < 0 || component >= 3) {
        return;
    }
    const auto mode = hslTrackMode(component);
    for (int sector = 0; sector < 8; ++sector) {
        const QSignalBlocker blocker(hslSliders_[sector]);
        const int value = hslValues_[sector][component];
        hslSliders_[sector]->setValue(value);
        hslSliders_[sector]->setTrackMode(mode);
        updateHslBadge(hslValueLabels_[sector], value);
    }
}
