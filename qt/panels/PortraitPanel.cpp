#include "PortraitPanel.h"

#include "ResetSlider.h"

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTabBar>
#include <QVBoxLayout>
#include <algorithm>

PortraitPanel::PortraitPanel(QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("portraitPanel"));
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    auto *heading = new QLabel(tr("人像美化"), this);
    heading->setObjectName(QStringLiteral("portraitHeading"));
    layout->addWidget(heading);
    auto *targetBox = new QWidget(this);
    targetBox->setObjectName(QStringLiteral("portraitTargets"));
    auto *targetLayout = new QVBoxLayout(targetBox);
    targetLayout->setContentsMargins(14, 10, 14, 10);
    targetLayout->setSpacing(8);
    status_ = new QLabel(tr("等待人物识别"), targetBox);
    status_->setObjectName(QStringLiteral("analysisStatus"));
    status_->setWordWrap(true);
    targetLayout->addWidget(status_);
    auto *row = new QHBoxLayout;
    row->addWidget(new QLabel(tr("调整人物"), targetBox));
    target_ = new QComboBox(targetBox);
    target_->setObjectName(QStringLiteral("portraitTarget"));
    target_->addItem(tr("所有人"), -1);
    row->addWidget(target_, 1);
    targetLayout->addLayout(row);
    layout->addWidget(targetBox);
    connect(target_, &QComboBox::currentIndexChanged, this, [this](int index) {
        updateControlAvailability();
        emit targetChanged(target_->itemData(index).toInt());
    });

    auto *tabs = new QTabBar(this);
    tabs->setObjectName(QStringLiteral("portraitSections"));
    tabs->setExpanding(true);
    tabs->setUsesScrollButtons(true);
    tabs->setElideMode(Qt::ElideNone);
    const QStringList names = {tr("祛除瑕疵"), tr("皮肤调整"),
                               tr("眼部牙齿"), tr("面部重塑")};
    for (const auto &name : names) tabs->addTab(name);
    layout->addWidget(tabs);
    sections_ = new QStackedWidget(this);
    layout->addWidget(sections_, 1);
    connect(tabs, &QTabBar::currentChanged, sections_, &QStackedWidget::setCurrentIndex);

    for (int group = 0; group < names.size(); ++group) {
        auto *scroll = new QScrollArea(sections_);
        scroll->setWidgetResizable(true);
        scroll->setFrameShape(QFrame::NoFrame);
        scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        auto *page = new QWidget(scroll);
        auto *controls = new QVBoxLayout(page);
        controls->setContentsMargins(14, 8, 14, 16);
        controls->setSpacing(0);
        auto *sectionTitle = new QLabel(names[group], page);
        sectionTitle->setObjectName(QStringLiteral("portraitSectionTitle"));
        controls->addWidget(sectionTitle);
        for (size_t index = 0; index < kPortraitControls.size(); ++index) {
            const auto &control = kPortraitControls[index];
            if (control.group != group) continue;
            auto *field = new QWidget(page);
            field->setObjectName(QStringLiteral("portraitControl"));
            field->setMinimumHeight(58);
            auto *column = new QVBoxLayout(field);
            column->setContentsMargins(0, 6, 0, 6);
            column->setSpacing(4);
            auto *labels = new QHBoxLayout;
            auto *label = new QLabel(QString::fromUtf8(control.label), field);
            label->setObjectName(QStringLiteral("rowLabel"));
            labels->addWidget(label, 1);
            auto *value = new QSpinBox(field);
            value->setObjectName(QString::fromLatin1(control.key) + QStringLiteral("Value"));
            value->setRange(control.minimum, control.maximum);
            value->setValue(control.default_value);
            value->setButtonSymbols(QAbstractSpinBox::NoButtons);
            value->setAlignment(Qt::AlignRight);
            value->setFixedWidth(54);
            value->setAccessibleName(QString::fromUtf8(control.label));
            labels->addWidget(value);
            column->addLayout(labels);
            auto *slider = new ResetSlider(Qt::Horizontal, field);
            slider->setObjectName(QString::fromLatin1(control.key) + QStringLiteral("Slider"));
            slider->setRange(control.minimum, control.maximum);
            slider->setDefaultValue(control.default_value);
            slider->setValue(control.default_value);
            slider->setAccessibleName(QString::fromUtf8(control.label));
            slider->setToolTip(tr("双击复位为 %1").arg(control.default_value));
            label->setBuddy(slider);
            column->addWidget(slider);
            controls->addWidget(field);
            sliders_[index] = slider;
            values_[index] = value;
            connect(value, &QSpinBox::valueChanged, slider, &QSlider::setValue);
            connect(slider, &QSlider::valueChanged, this, [this, index, value](int amount) {
                const QSignalBlocker blocker(value);
                value->setValue(amount);
                emit portraitChanged(int(index), amount);
            });
        }
        auto *reset = new QPushButton(tr("重置本组"), page);
        reset->setObjectName(QStringLiteral("portraitReset"));
        connect(reset, &QPushButton::clicked, this, [this, group] {
            for (size_t i = 0; i < kPortraitControls.size(); ++i)
                if (kPortraitControls[i].group == group)
                    sliders_[i]->setValue(kPortraitControls[i].default_value);
        });
        controls->addSpacing(12);
        controls->addWidget(reset);
        controls->addStretch();
        scroll->setWidget(page);
        sections_->addWidget(scroll);
    }
    tabs->setCurrentIndex(1);
    sections_->setCurrentIndex(1);
}

void PortraitPanel::setAdjustments(const PmAdjustments &adjustments) {
    for (size_t i = 0; i < kPortraitControls.size(); ++i) {
        const QSignalBlocker sliderBlock(sliders_[i]);
        const QSignalBlocker valueBlock(values_[i]);
        const int value = qRound(adjustments.*(kPortraitControls[i].member));
        sliders_[i]->setValue(value);
        values_[i]->setValue(value);
    }
}

void PortraitPanel::setAnalysisState(int faceCount, const QString &status,
                                     const std::array<int, 4> &maskFaces) {
    faceCount_ = faceCount;
    analysisText_ = status;
    maskFaces_ = maskFaces;
    const int selected = target_->currentData().toInt();
    const QSignalBlocker blocker(target_);
    target_->clear();
    target_->addItem(tr("所有人"), -1);
    for (int i = 0; i < faceCount; ++i) {
        const bool hasMask = std::find(maskFaces_.begin(), maskFaces_.end(), i) != maskFaces_.end();
        target_->addItem(hasMask ? tr("人物 %1").arg(i + 1) : tr("人物 %1（仅塑形）").arg(i + 1), i);
    }
    target_->setCurrentIndex(qMax(0, target_->findData(selected)));
    target_->setEnabled(faceCount > 0);
    updateControlAvailability();
}

void PortraitPanel::updateControlAvailability() {
    const int selected = target_->currentData().toInt();
    const bool supported = selected < 0 ||
        std::find(maskFaces_.begin(), maskFaces_.end(), selected) != maskFaces_.end();
    for (size_t i = 0; i < kPortraitControls.size(); ++i) {
        const bool enabled = supported || kPortraitControls[i].group == 3;
        sliders_[i]->setEnabled(enabled);
        values_[i]->setEnabled(enabled);
    }
    QString text = analysisText_;
    const int covered = std::count_if(maskFaces_.begin(), maskFaces_.end(),
        [this](int face) { return face >= 0 && face < faceCount_; });
    if (!supported)
        text += tr("\n该人物的肤色和眼牙区域未识别，可进行面部塑形。");
    else if (selected < 0 && covered < faceCount_)
        text += tr("\n%1/%2 人支持肤色和眼牙调整；其余人物仅支持塑形。").arg(covered).arg(faceCount_);
    status_->setText(text);
}
