#include "PortraitPanel.h"

#include "ResetSlider.h"
#include "ToolGroup.h"

#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QVBoxLayout>

PortraitPanel::PortraitPanel(QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("portraitPanel"));
    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(scroll_);

    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    scroll_->setWidget(container);

    auto *top = new QWidget(container);
    auto *topLayout = new QVBoxLayout(top);
    topLayout->setContentsMargins(14, 10, 14, 10);
    topLayout->setSpacing(8);
    status_ = new QLabel(tr("等待 AI 分析"), top);
    status_->setObjectName(QStringLiteral("analysisStatus"));
    status_->setWordWrap(true);
    topLayout->addWidget(status_);

    auto *targetRow = new QHBoxLayout;
    targetRow->setSpacing(9);
    auto *targetLabel = new QLabel(tr("目标"), top);
    targetLabel->setObjectName(QStringLiteral("rowLabel"));
    targetLabel->setFixedWidth(76);
    target_ = new QComboBox(top);
    target_->addItem(tr("所有人"), -1);
    targetRow->addWidget(targetLabel);
    targetRow->addWidget(target_, 1);
    topLayout->addLayout(targetRow);
    layout->addWidget(top);
    connect(target_, &QComboBox::currentIndexChanged, this, [this](int index) {
        emit targetChanged(target_->itemData(index).toInt());
    });

    auto addControl = [this](ToolGroup *group, const QString &name, int field,
                             ResetSlider *&slider, QLabel *&valueLabel) {
        auto *rowWidget = new QWidget;
        auto *row = new QHBoxLayout(rowWidget);
        row->setContentsMargins(0, 0, 0, 0);
        row->setSpacing(9);
        auto *label = new QLabel(name, rowWidget);
        label->setObjectName(QStringLiteral("rowLabel"));
        label->setFixedWidth(76);
        slider = new ResetSlider(Qt::Horizontal, rowWidget);
        slider->setRange(0, 100);
        valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
        valueLabel->setObjectName(QStringLiteral("valueOutput"));
        valueLabel->setFixedWidth(52);
        valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        row->addWidget(label);
        row->addWidget(slider, 1);
        row->addWidget(valueLabel);
        group->body()->addWidget(rowWidget);
        connect(slider, &QSlider::valueChanged, this,
                [this, group, field, valueLabel](int value) {
                    valueLabel->setText(QString::number(value));
                    group->refreshReset();
                    emit portraitChanged(field, value);
                });
    };

    blemishGroup_ = new ToolGroup(tr("去除瑕疵"), container);
    blemishGroup_->setResetCallback([this] { blemishSlider_->setValue(0); });
    blemishGroup_->setModifiedCallback(
        [this] { return blemishSlider_->value() != 0; });
    layout->addWidget(blemishGroup_);
    addControl(blemishGroup_, tr("祛斑祛痘"), 1, blemishSlider_, blemishValue_);

    smoothingGroup_ = new ToolGroup(tr("磨皮"), container);
    smoothingGroup_->setResetCallback([this] {
        neutralGraySlider_->setValue(0);
        waterySlider_->setValue(0);
    });
    smoothingGroup_->setModifiedCallback([this] {
        return neutralGraySlider_->value() != 0 || waterySlider_->value() != 0;
    });
    layout->addWidget(smoothingGroup_);
    addControl(smoothingGroup_, tr("中性灰磨皮"), 0, neutralGraySlider_,
               neutralGrayValue_);
    addControl(smoothingGroup_, tr("水润磨皮"), 5, waterySlider_, wateryValue_);

    layout->addStretch();
    blemishGroup_->refreshReset();
    smoothingGroup_->refreshReset();
}

void PortraitPanel::setAdjustments(const PmAdjustments &adjustments) {
    const struct {
        ResetSlider *slider;
        QLabel *label;
        float value;
    } controls[] = {
        {neutralGraySlider_, neutralGrayValue_, adjustments.skin_smooth},
        {blemishSlider_, blemishValue_, adjustments.blemish},
        {waterySlider_, wateryValue_, adjustments.skin_glow},
    };
    for (const auto &control : controls) {
        const int value = qBound(0, qRound(control.value), 100);
        const QSignalBlocker blocker(control.slider);
        control.slider->setValue(value);
        control.label->setText(QString::number(value));
    }
    blemishGroup_->refreshReset();
    smoothingGroup_->refreshReset();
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
}
