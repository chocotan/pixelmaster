#include "ToolGroup.h"

#include <QEvent>
#include <QHBoxLayout>
#include <QLabel>
#include <QMouseEvent>
#include <QStyle>
#include <QToolButton>
#include <QVBoxLayout>

ToolGroup::ToolGroup(const QString &title, QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("toolGroup"));
    setAttribute(Qt::WA_StyledBackground, true);
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    header_ = new QWidget(this);
    header_->setObjectName(QStringLiteral("groupHeader"));
    header_->setFixedHeight(38);
    header_->setCursor(Qt::PointingHandCursor);
    header_->installEventFilter(this);
    headerLayout_ = new QHBoxLayout(header_);
    headerLayout_->setContentsMargins(12, 0, 8, 0);
    headerLayout_->setSpacing(6);

    dot_ = new QLabel(QStringLiteral("●"), header_);
    dot_->setObjectName(QStringLiteral("groupModifiedDot"));
    dot_->setVisible(false);
    dot_->setToolTip(tr("此分组包含已修改的参数"));
    headerLayout_->addWidget(dot_);

    auto *titleLabel = new QLabel(title, header_);
    titleLabel->setObjectName(QStringLiteral("groupTitle"));
    headerLayout_->addWidget(titleLabel);
    headerLayout_->addStretch();

    reset_ = new QToolButton(header_);
    reset_->setObjectName(QStringLiteral("groupReset"));
    reset_->setText(tr("重置"));
    reset_->setToolTip(tr("重置 %1").arg(title));
    reset_->setVisible(false); // shown only while the group is modified
    reset_->setCursor(Qt::PointingHandCursor);
    headerLayout_->addWidget(reset_);
    connect(reset_, &QToolButton::clicked, this, [this] {
        if (resetCallback_) resetCallback_();
        refreshReset();
    });

    chevron_ = new QToolButton(header_);
    chevron_->setObjectName(QStringLiteral("groupChevron"));
    chevron_->setArrowType(Qt::DownArrow);
    chevron_->setCursor(Qt::PointingHandCursor);
    headerLayout_->addWidget(chevron_);
    connect(chevron_, &QToolButton::clicked, this,
            [this] { setExpanded(!expanded_); });
    layout->addWidget(header_);

    body_ = new QWidget(this);
    body_->setObjectName(QStringLiteral("groupBody"));
    bodyLayout_ = new QVBoxLayout(body_);
    bodyLayout_->setContentsMargins(12, 4, 12, 12);
    bodyLayout_->setSpacing(8);
    layout->addWidget(body_);
}

void ToolGroup::addHeaderExtra(QWidget *widget) {
    // Extras sit between the stretch and the reset button.
    headerLayout_->insertWidget(headerLayout_->indexOf(reset_), widget);
}

void ToolGroup::refreshReset() {
    const bool mod = modifiedCallback_ && modifiedCallback_();
    reset_->setVisible(mod);
    if (dot_) dot_->setVisible(mod);
    if (property("modified").toBool() != mod) {
        setProperty("modified", mod);
        style()->unpolish(this);
        style()->polish(this);
    }
}

void ToolGroup::setExpanded(bool expanded) {
    expanded_ = expanded;
    body_->setVisible(expanded);
    chevron_->setArrowType(expanded ? Qt::DownArrow : Qt::RightArrow);
}

bool ToolGroup::eventFilter(QObject *watched, QEvent *event) {
    // Whole header toggles the group, like the prototype's <summary>.
    if (watched == header_ && event->type() == QEvent::MouseButtonPress) {
        auto *mouse = static_cast<QMouseEvent *>(event);
        if (mouse->button() == Qt::LeftButton) {
            setExpanded(!expanded_);
            return true;
        }
    }
    return QWidget::eventFilter(watched, event);
}
