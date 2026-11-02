#pragma once

#include <QByteArray>
#include <QJsonObject>
#include <QPointF>
#include <QSizeF>
#include <QString>
#include <QVector>

// Helpers for the user-drawn local masks (radial / linear / brush) persisted
// inside each photo's `localMasks` params object under "custom:0".."custom:7".
// All geometry is normalized (0..1 per axis) so it survives resolution and
// aspect changes; rasterization maps x -> [0, w), y -> [0, h).
namespace CustomMasks {

constexpr int kMaxSlots = 8;
constexpr const char *kTypeRadial = "radial";
constexpr const char *kTypeLinear = "linear";
constexpr const char *kTypeBrush = "brush";

QString slotKey(int slot); // "custom:<slot>"
bool isCustomKey(const QString &key, int *slot = nullptr);

QString typeOf(const QJsonObject &mask);
bool visible(const QJsonObject &mask);   // default true
bool invert(const QJsonObject &mask);    // default false
double feather(const QJsonObject &mask); // 0..100, default 50

QJsonObject create(int id, const QString &name, const QString &type);

// Radial: normalized center + per-axis radii (rx vs width, ry vs height).
QPointF radialCenter(const QJsonObject &mask);
QSizeF radialRadius(const QJsonObject &mask);
void setRadial(QJsonObject &mask, const QPointF &center, const QSizeF &radius);

// Linear: normalized endpoints p0 (coverage 0) -> p1 (coverage 1).
QPointF linearP0(const QJsonObject &mask);
QPointF linearP1(const QJsonObject &mask);
void setLinear(QJsonObject &mask, const QPointF &p0, const QPointF &p1);

// Brush tool defaults stored on the mask; every stroke also carries its own
// size/feather/flow/erase so later tool changes never rewrite old strokes.
double brushSize(const QJsonObject &mask);    // normalized radius (of max dim)
double brushFeather(const QJsonObject &mask); // 0..100
double brushFlow(const QJsonObject &mask);    // 1..100
bool brushErase(const QJsonObject &mask);
void setBrushDefaults(QJsonObject &mask, double size, double feather,
                      double flow, bool erase);

QJsonObject makeStroke(double radius, double feather, double flow, bool erase,
                       const QVector<QPointF> &points);
void appendStroke(QJsonObject &mask, const QJsonObject &stroke);

// Rasterize one mask's coverage into `out` (w*h samples at `stride` bytes).
// Handles visible/invert. Result 0..255.
void rasterize(const QJsonObject &mask, int w, int h, quint8 *out,
               int stride = 1);

// Rasterize all present "custom:N" slots into an interleaved 8-channel bank
// (w*h*8 bytes); absent or invisible slots stay 0.
QByteArray rasterizeBank(const QJsonObject &localMasks, int w, int h);

// Per-record curves/HSL shared by AI ("3:0") and custom ("custom:0") slots.
QVector<QPointF> curvePoints(const QJsonObject &slot, int channel);
bool curveChannelIdentity(const QJsonObject &slot, int channel);
bool curvesIdentity(const QJsonObject &slot);
int hslValue(const QJsonObject &slot, int sector, int component);

} // namespace CustomMasks
