#pragma once

#include <QWidget>

#include <functional>

class QHBoxLayout;
class QLabel;
class QToolButton;
class QVBoxLayout;

// Collapsible inspector group mirroring the prototype's <details class=
// "tool-group">: 42px header (title + optional extra + reset + chevron) and
// a padded body. The reset button is visible only while `isModified` holds.
class ToolGroup final : public QWidget {
    Q_OBJECT

public:
    explicit ToolGroup(const QString &title, QWidget *parent = nullptr);

    QVBoxLayout *body() const { return bodyLayout_; }
    void addHeaderExtra(QWidget *widget);
    void setResetCallback(std::function<void()> callback) {
        resetCallback_ = std::move(callback);
    }
    void setModifiedCallback(std::function<bool()> callback) {
        modifiedCallback_ = std::move(callback);
    }
    void refreshReset();
    void setExpanded(bool expanded);
    bool expanded() const { return expanded_; }

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

private:
    QLabel *dot_ = nullptr;
    QToolButton *chevron_ = nullptr;
    QToolButton *reset_ = nullptr;
    QWidget *header_ = nullptr;
    QWidget *body_ = nullptr;
    QHBoxLayout *headerLayout_ = nullptr;
    QVBoxLayout *bodyLayout_ = nullptr;
    std::function<void()> resetCallback_;
    std::function<bool()> modifiedCallback_;
    bool expanded_ = true;
};
