#pragma once

#include <QJsonObject>
#include <QSize>
#include <QWidget>

class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QKeyEvent;
class QPushButton;
class QSlider;

class CropPanel final : public QWidget {
    Q_OBJECT
public:
    explicit CropPanel(QWidget *parent = nullptr);
    // Sizes are decoder EXIF-oriented dimensions, not encoded sensor dimensions.
    bool begin(QSize orientedSource, const QJsonObject &crop);
    bool isActive() const { return active_; }
    QSize sourceSize() const { return source_; }
    QJsonObject draft() const { return draft_; }
    QJsonObject geometry() const { return geometry_; }
    bool drag(const QJsonObject &start, int handle, QPointF normalizedSourceDelta);
    bool handleKey(int key);

public slots:
    void apply();
    void cancel();
    void reset();
    void finishInteraction();

signals:
    void transactionStarted();
    void previewChanged(QJsonObject crop);
    void applied(QJsonObject crop);
    void cancelled();
    void interactionFinished();

protected:
    void keyPressEvent(QKeyEvent *event) override;

private:
    bool edit(const QJsonObject &candidate, int action, int handle = 0,
              QPointF delta = {});
    bool calculate(const QJsonObject &candidate, int action, int handle,
                   QPointF delta, QJsonObject *result);
    void syncControls();
    void changeAspect();
    void setStraighten(double value);
    QJsonObject draft_;
    QJsonObject baseline_;
    QJsonObject geometry_;
    QSize source_;
    bool active_ = false;
    QComboBox *aspect_ = nullptr;
    QWidget *customRow_ = nullptr;
    QDoubleSpinBox *customWidth_ = nullptr;
    QDoubleSpinBox *customHeight_ = nullptr;
    QDoubleSpinBox *angle_ = nullptr;
    QSlider *angleSlider_ = nullptr;
    QPushButton *flipH_ = nullptr;
    QPushButton *flipV_ = nullptr;
    QLabel *dimensions_ = nullptr;
    QLabel *status_ = nullptr;
};
