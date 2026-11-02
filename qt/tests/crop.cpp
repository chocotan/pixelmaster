#include "CropPanel.h"
#include "CropOverlay.h"
#include "pm_crop.h"

#include <QComboBox>
#include <QDoubleSpinBox>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QSignalSpy>
#include <QtTest>
#include <cmath>

namespace {
QJsonObject selection() {
    return {{"rect", QJsonObject{{"x",0.2},{"y",0.2},{"width",0.5},{"height",0.5}}}};
}
QPointF mapOutput(const QJsonObject &geometry, QPointF uv) {
    const auto a = geometry.value("affine").toArray();
    return {a[0].toDouble()*uv.x()+a[1].toDouble()*uv.y()+a[2].toDouble(),
            a[3].toDouble()*uv.x()+a[4].toDouble()*uv.y()+a[5].toDouble()};
}
class TestCanvas final : public QWidget {
public:
    explicit TestCanvas(CropOverlay *overlay) : overlay_(overlay) {
        resize(600,400); setFocusPolicy(Qt::StrongFocus); setMouseTracking(true);
        connect(overlay_, &CropOverlay::repaintRequested, this, qOverload<>(&QWidget::update));
    }
protected:
    void paintEvent(QPaintEvent *) override {
        QPainter painter(this); painter.fillRect(rect(),Qt::darkGray); overlay_->paint(painter,rect());
    }
    void mousePressEvent(QMouseEvent *e) override {
        overlay_->press({e->position().x()/width(),e->position().y()/height()},size());
    }
    void mouseMoveEvent(QMouseEvent *e) override {
        overlay_->move({e->position().x()/width(),e->position().y()/height()});
    }
    void mouseReleaseEvent(QMouseEvent *) override { overlay_->release(); }
    void keyPressEvent(QKeyEvent *e) override { if (!overlay_->handleKey(e->key())) QWidget::keyPressEvent(e); }
private:
    CropOverlay *overlay_;
};
}

class CropTests final : public QObject {
    Q_OBJECT
private slots:
    void transactionAndRealPointerEvents() {
        CropPanel panel;
        CropOverlay overlay(&panel);
        TestCanvas canvas(&overlay);
        QVERIFY(panel.begin({600,400},selection()));
        const auto original = panel.draft();
        const auto originalGeometry = panel.geometry();
        QSignalSpy preview(&panel,&CropPanel::previewChanged);
        QSignalSpy cancel(&panel,&CropPanel::cancelled);
        QSignalSpy apply(&panel,&CropPanel::applied);
        QSignalSpy settled(&panel,&CropPanel::interactionFinished);
        canvas.show();
        QTest::mousePress(&canvas,Qt::LeftButton,Qt::NoModifier,{270,180});
        QVERIFY(overlay.isDragging());
        QTest::mouseMove(&canvas,{300,200});
        QTest::mouseRelease(&canvas,Qt::LeftButton,Qt::NoModifier,{300,200});
        QVERIFY(!overlay.isDragging());
        QCOMPARE(settled.count(),1);
        QVERIFY(preview.count()>0);
        const auto moved = panel.draft().value("rect").toObject();
        QVERIFY(std::abs(moved.value("x").toDouble()-0.25)<1e-9);
        QVERIFY(std::abs(moved.value("y").toDouble()-0.25)<1e-9);
        QTest::keyClick(&canvas,Qt::Key_Escape);
        QCOMPARE(cancel.count(),1);
        QCOMPARE(apply.count(),0);
        QCOMPARE(panel.draft(),original);
        QCOMPARE(panel.geometry(),originalGeometry);
        QVERIFY(!panel.isActive());
        QVERIFY(panel.begin({600,400},selection()));
        QTest::keyClick(&canvas,Qt::Key_Return);
        QCOMPARE(apply.count(),1);
        QCOMPARE(cancel.count(),1);
        QVERIFY(!panel.isActive());
    }
    void eightHandlesAndCumulativeMoves() {
        const QPointF inward[] = {{0.04,0.04},{0,0.04},{-0.04,0.04},{-0.04,0},
                                  {-0.04,-0.04},{0,-0.04},{0.04,-0.04},{0.04,0}};
        CropPanel panel;
        CropOverlay overlay(&panel);
        for (int i=0;i<8;++i) {
            QVERIFY(panel.begin({600,400},selection()));
            const auto original = panel.draft();
            const auto p = overlay.handles()[i];
            QVERIFY(overlay.press(p,{600,400}));
            overlay.move(p+inward[i]);
            overlay.release();
            QVERIFY2(panel.draft()!=original,qPrintable(QString::number(i)));
            const auto rect=panel.draft().value("rect").toObject();
            QVERIFY(rect.value("width").toDouble()<=0.5+1e-9);
            QVERIFY(rect.value("height").toDouble()<=0.5+1e-9);
        }
        QVERIFY(panel.begin({600,400},selection()));
        QVERIFY(overlay.press({0.45,0.45},{600,400}));
        overlay.move({0.50,0.45});
        overlay.move({0.55,0.45});
        QCOMPARE(panel.draft().value("rect").toObject().value("x").toDouble(),0.3);
        overlay.move({4,4});
        overlay.release();
        const auto edge=panel.draft().value("rect").toObject();
        QVERIFY(edge.value("x").toDouble()+edge.value("width").toDouble()<=1.0+1e-8);
        QVERIFY(!overlay.press({-0.5,-0.5},{600,400}));
    }
    void ratiosCustomAndRotation() {
        CropPanel panel;
        QVERIFY(panel.begin({600,400},{}));
        auto *aspect=panel.findChild<QComboBox *>("cropAspect");
        auto *cw=panel.findChild<QPushButton *>("cropRotateCW");
        auto *ccw=panel.findChild<QPushButton *>("cropRotateCCW");
        QVERIFY(aspect && cw && ccw);
        aspect->setCurrentIndex(aspect->findData("fourFive"));
        auto size=panel.geometry().value("nativeSize").toArray();
        QCOMPARE(size,QJsonArray({320,400}));
        const auto rect=panel.draft().value("rect");
        cw->click();
        QCOMPARE(panel.draft().value("rect"),rect);
        QCOMPARE(panel.geometry().value("nativeSize").toArray(),QJsonArray({400,320}));
        ccw->click();
        QCOMPARE(panel.draft().value("rect"),rect);
        QCOMPARE(panel.geometry().value("nativeSize").toArray(),QJsonArray({320,400}));
        aspect->setCurrentIndex(aspect->findData("custom"));
        auto *width=panel.findChild<QDoubleSpinBox *>("cropCustomWidth");
        auto *height=panel.findChild<QDoubleSpinBox *>("cropCustomHeight");
        width->setValue(7); height->setValue(5);
        QVERIFY(QMetaObject::invokeMethod(width,"editingFinished",Qt::DirectConnection));
        const auto a=panel.draft().value("aspect").toObject();
        QCOMPARE(a.value("width").toDouble(),7.0);
        QCOMPARE(a.value("height").toDouble(),5.0);
        const auto r=panel.draft().value("rect").toObject();
        QVERIFY(std::abs(r.value("width").toDouble()*600/(r.value("height").toDouble()*400)-1.4)<1e-8);
        aspect->setCurrentIndex(aspect->findData("square"));
        QCOMPARE(panel.draft().value("aspect").toObject().value("kind").toString(),QString("square"));
        QVERIFY(!panel.draft().value("aspect").toObject().contains("width"));
        panel.reset();
        QCOMPARE(panel.geometry().value("nativeSize").toArray(),QJsonArray({600,400}));
    }
    void allPresetsAndLockedHandles() {
        CropPanel panel;
        CropOverlay overlay(&panel);
        const QList<QPair<QString,double>> presets = {{"original",1.5},{"square",1.0},
            {"fourThree",4.0/3.0},{"fourFive",4.0/5.0},{"eightFiveEleven",8.5/11},
            {"fiveSeven",5.0/7.0},{"threeTwo",1.5},{"sixteenNine",16.0/9.0},{"sixteenTen",1.6}};
        for (const auto &preset:presets) {
            QVERIFY(panel.begin({600,400},{}));
            auto *aspect=panel.findChild<QComboBox *>("cropAspect");
            aspect->setCurrentIndex(aspect->findData(preset.first));
            const auto r=panel.draft().value("rect").toObject();
            QVERIFY(std::abs(r.value("width").toDouble()*600/(r.value("height").toDouble()*400)-preset.second)<1e-8);
        }
        const QPointF inward[] = {{0.04,0.04},{0,0.04},{-0.04,0.04},{-0.04,0},
                                  {-0.04,-0.04},{0,-0.04},{0.04,-0.04},{0.04,0}};
        for (int i=0;i<8;++i) {
            auto crop=selection();
            crop["aspect"]=QJsonObject{{"kind","square"}};
            // A square pixel crop has normalized width/height = source height/width.
            crop["rect"]=QJsonObject{{"x",0.2},{"y",0.2},{"width",0.3},{"height",0.45}};
            crop["straighten"]=15;
            crop["quarterTurns"]=1;
            crop["flipH"]=true;
            QVERIFY(panel.begin({600,400},crop));
            const auto start=overlay.handles()[i];
            QVERIFY(overlay.press(start,{600,400}));
            overlay.move(start+inward[i]); overlay.release();
            const auto r=panel.draft().value("rect").toObject();
            QVERIFY(std::abs(r.value("width").toDouble()*600/(r.value("height").toDouble()*400)-1.0)<1e-8);
            for (auto p:overlay.handles()) QVERIFY(p.x()>=-1e-8 && p.x()<=1+1e-8 && p.y()>=-1e-8 && p.y()<=1+1e-8);
        }
    }
    void panelKeyboardActions() {
        CropPanel panel;
        QSignalSpy applied(&panel,&CropPanel::applied);
        QSignalSpy cancelled(&panel,&CropPanel::cancelled);
        QVERIFY(panel.begin({600,400},{}));
        QTest::keyPress(&panel,Qt::Key_Return);
        QCOMPARE(applied.count(),1);
        QVERIFY(panel.begin({600,400},{}));
        QTest::keyPress(&panel,Qt::Key_Escape);
        QCOMPARE(cancelled.count(),1);
    }
    void flipsAndStraightenMapping() {
        CropPanel panel;
        CropOverlay overlay(&panel);
        QVERIFY(panel.begin({600,400},selection()));
        const auto geometry=panel.geometry();
        const auto handles=overlay.handles();
        panel.findChild<QPushButton *>("cropFlipH")->click();
        QCOMPARE(mapOutput(panel.geometry(),{0,0}),mapOutput(geometry,{1,0}));
        QCOMPARE(overlay.handles(),handles);
        panel.findChild<QPushButton *>("cropFlipV")->click();
        QCOMPARE(mapOutput(panel.geometry(),{0,0}),mapOutput(geometry,{1,1}));
        auto *angle=panel.findChild<QDoubleSpinBox *>("cropStraighten");
        angle->setValue(20);
        const auto points=overlay.handles();
        QVERIFY(points!=handles);
        const auto p=points[0];
        const double radians=-20*std::acos(-1.0)/180;
        const double x=(0.2-0.5)*600,y=(0.2-0.5)*400;
        QVERIFY(std::abs(p.x()-(std::cos(radians)*x-std::sin(radians)*y+300)/600)<1e-9);
        QVERIFY(std::abs(p.y()-(std::sin(radians)*x+std::cos(radians)*y+200)/400)<1e-9);
        for (auto point:points) QVERIFY(point.x()>=-1e-8 && point.x()<=1+1e-8 && point.y()>=-1e-8 && point.y()<=1+1e-8);
        const auto start=panel.draft();
        QVERIFY(overlay.press((points[0]+points[4])*0.5,{600,400}));
        const auto center=(points[0]+points[4])*0.5;
        overlay.move(center+QPointF(0.01,0)); overlay.release();
        const auto moved=panel.draft().value("rect").toObject();
        const auto original=start.value("rect").toObject();
        QVERIFY(std::abs(moved.value("x").toDouble()-original.value("x").toDouble()-std::cos(radians)*0.01)<1e-9);
        QVERIFY(std::abs(moved.value("y").toDouble()-original.value("y").toDouble()+std::sin(radians)*0.01*600/400)<1e-9);
    }
    void existingCropExtensionsAndOrientedInput() {
        CropPanel panel;
        auto crop=selection();
        crop["futureCrop"]=QJsonObject{{"version",9}};
        auto rect=crop.value("rect").toObject(); rect["futureRect"]=true; crop["rect"]=rect;
        QVERIFY(panel.begin({400,600},crop));
        QCOMPARE(panel.geometry().value("nativeSize").toArray(),QJsonArray({200,300}));
        panel.findChild<QPushButton *>("cropRotateCW")->click();
        QCOMPARE(panel.geometry().value("nativeSize").toArray(),QJsonArray({300,200}));
        QCOMPARE(panel.draft().value("futureCrop").toObject().value("version").toInt(),9);
        QVERIFY(panel.draft().value("rect").toObject().value("futureRect").toBool());
        panel.reset();
        QCOMPARE(panel.draft().value("futureCrop").toObject().value("version").toInt(),9);
        QCOMPARE(panel.geometry().value("nativeSize").toArray(),QJsonArray({400,600}));
        QVERIFY(!panel.begin({0,600},{}));
        QVERIFY(!panel.isActive());
        QVERIFY(!panel.begin({400,600},QJsonObject{{"straighten",90}}));
        QVERIFY(!panel.begin({400,600},QJsonObject{{"rect",QJsonObject{{"x",0},{"y",0},{"width",2},{"height",1}}}}));
    }
    void paintAndTransactionSwitch() {
        CropPanel panel;
        CropOverlay overlay(&panel);
        QVERIFY(panel.begin({600,400},selection()));
        QVERIFY(overlay.press({0.45,0.45},{600,400}));
        QVERIFY(panel.begin({600,400},{}));
        QVERIFY(!overlay.isDragging());
        panel.cancel();
        QImage image(800,600,QImage::Format_ARGB32);
        image.fill(Qt::red);
        { QPainter painter(&image); overlay.paint(painter,{100,100,600,400}); }
        QCOMPARE(image.pixelColor(200,200),QColor(Qt::red));
        QVERIFY(panel.begin({600,400},selection()));
        { QPainter painter(&image); overlay.paint(painter,{100,100,600,400}); }
        QCOMPARE(image.pixelColor(20,20),QColor(Qt::red));
        QVERIFY(image.pixelColor(110,110)!=QColor(Qt::red));
        QCOMPARE(image.pixelColor(380,290),QColor(Qt::red));
    }
};
QTEST_MAIN(CropTests)
#include "crop.moc"
