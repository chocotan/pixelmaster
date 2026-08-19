#pragma once

#include <QSlider>

class QMouseEvent;

class ResetSlider final : public QSlider {
    Q_OBJECT

public:
    explicit ResetSlider(Qt::Orientation orientation, QWidget *parent = nullptr);

signals:
    void resetRequested();

protected:
    void mouseDoubleClickEvent(QMouseEvent *event) override;
};
