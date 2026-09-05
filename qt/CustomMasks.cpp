#include "CustomMasks.h"

#include <QJsonArray>

#include <algorithm>
#include <cmath>

namespace {

double number(const QJsonObject &object, const char *key, double fallback) {
    const QJsonValue value = object.value(QLatin1String(key));
    return value.isDouble() ? value.toDouble() : fallback;
}

float clamp01(float value) { return qBound(0.0f, value, 1.0f); }

float smoothstep(float t) {
    t = clamp01(t);
    return t * t * (3.0f - 2.0f * t);
}

quint8 toByte(float coverage) {
    return static_cast<quint8>(qBound(0.0f, coverage, 1.0f) * 255.0f + 0.5f);
}

void rasterizeRadial(const QJsonObject &mask, int w, int h, quint8 *out,
                     int stride) {
    const QPointF center = CustomMasks::radialCenter(mask);
    const QSizeF radius = CustomMasks::radialRadius(mask);
    const float rx = static_cast<float>(std::max(radius.width(), 1e-4));
    const float ry = static_cast<float>(std::max(radius.height(), 1e-4));
    const float feather = static_cast<float>(CustomMasks::feather(mask)) / 100.0f;
    // Coverage is 1 up to the inner radius, then falls to 0 at the outer
    // radius; the feather slider sizes that transition band.
    const float inner = 1.0f - qBound(0.0f, feather, 1.0f);
    const float band = std::max(1.0f - inner, 1e-3f);
    for (int y = 0; y < h; ++y) {
        const float ny = (y + 0.5f) / h;
        const float dy = (ny - static_cast<float>(center.y())) / ry;
        quint8 *line = out + static_cast<size_t>(y) * w * stride;
        for (int x = 0; x < w; ++x) {
            const float nx = (x + 0.5f) / w;
            const float dx = (nx - static_cast<float>(center.x())) / rx;
            const float d = std::sqrt(dx * dx + dy * dy);
            const float coverage = 1.0f - smoothstep((d - inner) / band);
            line[static_cast<size_t>(x) * stride] = toByte(coverage);
        }
    }
}

void rasterizeLinear(const QJsonObject &mask, int w, int h, quint8 *out,
                     int stride) {
    const QPointF p0 = CustomMasks::linearP0(mask);
    const QPointF p1 = CustomMasks::linearP1(mask);
    // Work in pixel space so the ramp is visually straight on any aspect.
    const float x0 = static_cast<float>(p0.x()) * w;
    const float y0 = static_cast<float>(p0.y()) * h;
    const float dx = static_cast<float>(p1.x()) * w - x0;
    const float dy = static_cast<float>(p1.y()) * h - y0;
    const float len2 = std::max(dx * dx + dy * dy, 1e-6f);
    const float feather = static_cast<float>(CustomMasks::feather(mask)) / 100.0f;
    // Feather widens the ramp beyond the endpoints instead of leaving a hard
    // 0/1 plateau right at p0/p1.
    const float ext = feather * 0.5f;
    const float scale = 1.0f + 2.0f * ext;
    for (int y = 0; y < h; ++y) {
        quint8 *line = out + static_cast<size_t>(y) * w * stride;
        for (int x = 0; x < w; ++x) {
            const float t =
                ((x + 0.5f - x0) * dx + (y + 0.5f - y0) * dy) / len2;
            line[static_cast<size_t>(x) * stride] =
                toByte(smoothstep((t + ext) / scale));
        }
    }
}

// One soft round dab stamped at pixel (px, py) with radius r; combine either
// adds (max) or erases (subtract) depending on `erase`.
void stampDab(int w, int h, quint8 *out, int stride, float px, float py,
              float r, float feather, float strength, bool erase) {
    const int x0 = std::max(0, static_cast<int>(std::floor(px - r)));
    const int x1 = std::min(w - 1, static_cast<int>(std::ceil(px + r)));
    const int y0 = std::max(0, static_cast<int>(std::floor(py - r)));
    const int y1 = std::min(h - 1, static_cast<int>(std::ceil(py + r)));
    const float inner = 1.0f - qBound(0.0f, feather, 1.0f);
    const float band = std::max(1.0f - inner, 1e-3f);
    for (int y = y0; y <= y1; ++y) {
        quint8 *line = out + static_cast<size_t>(y) * w * stride;
        const float dy = (y + 0.5f) - py;
        for (int x = x0; x <= x1; ++x) {
            const float dx = (x + 0.5f) - px;
            const float d = std::sqrt(dx * dx + dy * dy) / std::max(r, 1e-3f);
            if (d >= 1.0f) continue;
            const float falloff = 1.0f - smoothstep((d - inner) / band);
            const int delta = qRound(strength * falloff * 255.0f);
            quint8 &cell = line[static_cast<size_t>(x) * stride];
            if (erase) {
                cell = static_cast<quint8>(std::max(0, int(cell) - delta));
            } else if (delta > int(cell)) {
                cell = static_cast<quint8>(std::min(255, delta));
            }
        }
    }
}

void rasterizeBrush(const QJsonObject &mask, int w, int h, quint8 *out,
                    int stride) {
    // Clear only this channel's samples (stride gaps belong to neighbours).
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            out[(static_cast<size_t>(y) * w + x) * stride] = 0;
    const float maxDim = static_cast<float>(std::max(w, h));
    const QJsonArray strokes =
        mask.value(QStringLiteral("strokes")).toArray();
    for (const QJsonValue &entry : strokes) {
        const QJsonObject stroke = entry.toObject();
        const float radius =
            static_cast<float>(number(stroke, "radius", 0.05)) * maxDim;
        if (radius < 0.5f) continue;
        const float feather =
            static_cast<float>(number(stroke, "feather", 50.0)) / 100.0f;
        const float flow =
            static_cast<float>(number(stroke, "flow", 100.0)) / 100.0f;
        const bool erase = stroke.value(QStringLiteral("erase")).toBool(false);
        const QJsonArray points =
            stroke.value(QStringLiteral("points")).toArray();
        if (points.size() < 2) continue;
        // Flat normalized x,y pairs; stamp along the polyline at <= half
        // radius spacing so dabs merge into a continuous stroke.
        const float step = std::max(1.0f, radius * 0.5f);
        auto stamp = [&](float nx, float ny) {
            stampDab(w, h, out, stride, nx * w, ny * h, radius, feather, flow,
                     erase);
        };
        float prevX = static_cast<float>(points[0].toDouble());
        float prevY = static_cast<float>(points[1].toDouble());
        stamp(prevX, prevY);
        for (int i = 2; i + 1 < points.size(); i += 2) {
            const float nx = static_cast<float>(points[i].toDouble());
            const float ny = static_cast<float>(points[i + 1].toDouble());
            const float segX = (nx - prevX) * w;
            const float segY = (ny - prevY) * h;
            const float segLen = std::sqrt(segX * segX + segY * segY);
            const int pieces = std::max(1, qRound(segLen / step));
            for (int piece = 1; piece <= pieces; ++piece) {
                const float t = piece / static_cast<float>(pieces);
                stamp(prevX + (nx - prevX) * t, prevY + (ny - prevY) * t);
            }
            prevX = nx;
            prevY = ny;
        }
    }
}

} // namespace

namespace CustomMasks {

QString slotKey(int slot) { return QStringLiteral("custom:%1").arg(slot); }

bool isCustomKey(const QString &key, int *slot) {
    if (!key.startsWith(QStringLiteral("custom:"))) return false;
    bool ok = false;
    const int value = key.mid(7).toInt(&ok);
    if (!ok || value < 0 || value >= kMaxSlots) return false;
    if (slot != nullptr) *slot = value;
    return true;
}

QString typeOf(const QJsonObject &mask) {
    return mask.value(QStringLiteral("type")).toString();
}

bool visible(const QJsonObject &mask) {
    return mask.value(QStringLiteral("visible")).toBool(true);
}

bool invert(const QJsonObject &mask) {
    return mask.value(QStringLiteral("invert")).toBool(false);
}

double feather(const QJsonObject &mask) {
    return number(mask, "feather", 50.0);
}

QJsonObject create(int id, const QString &name, const QString &type) {
    QJsonObject mask;
    mask.insert(QStringLiteral("id"), id);
    mask.insert(QStringLiteral("name"), name);
    mask.insert(QStringLiteral("type"), type);
    mask.insert(QStringLiteral("visible"), true);
    mask.insert(QStringLiteral("invert"), false);
    mask.insert(QStringLiteral("feather"), 50.0);
    if (type == QLatin1String(kTypeRadial)) {
        setRadial(mask, {0.5, 0.5}, {0.25, 0.25});
    } else if (type == QLatin1String(kTypeLinear)) {
        setLinear(mask, {0.3, 0.3}, {0.7, 0.7});
    } else {
        setBrushDefaults(mask, 0.0625, 50.0, 100.0, false);
        mask.insert(QStringLiteral("strokes"), QJsonArray());
    }
    return mask;
}

QPointF radialCenter(const QJsonObject &mask) {
    return {number(mask, "cx", 0.5), number(mask, "cy", 0.5)};
}

QSizeF radialRadius(const QJsonObject &mask) {
    return {number(mask, "rx", 0.25), number(mask, "ry", 0.25)};
}

void setRadial(QJsonObject &mask, const QPointF &center,
               const QSizeF &radius) {
    mask.insert(QStringLiteral("cx"), qBound(0.0, center.x(), 1.0));
    mask.insert(QStringLiteral("cy"), qBound(0.0, center.y(), 1.0));
    mask.insert(QStringLiteral("rx"), qBound(0.002, radius.width(), 1.5));
    mask.insert(QStringLiteral("ry"), qBound(0.002, radius.height(), 1.5));
}

QPointF linearP0(const QJsonObject &mask) {
    return {number(mask, "x0", 0.3), number(mask, "y0", 0.3)};
}

QPointF linearP1(const QJsonObject &mask) {
    return {number(mask, "x1", 0.7), number(mask, "y1", 0.7)};
}

void setLinear(QJsonObject &mask, const QPointF &p0, const QPointF &p1) {
    mask.insert(QStringLiteral("x0"), p0.x());
    mask.insert(QStringLiteral("y0"), p0.y());
    mask.insert(QStringLiteral("x1"), p1.x());
    mask.insert(QStringLiteral("y1"), p1.y());
}

double brushSize(const QJsonObject &mask) {
    return number(mask, "brushSize", 0.0625);
}

double brushFeather(const QJsonObject &mask) {
    return number(mask, "brushFeather", 50.0);
}

double brushFlow(const QJsonObject &mask) {
    return number(mask, "brushFlow", 100.0);
}

bool brushErase(const QJsonObject &mask) {
    return mask.value(QStringLiteral("brushErase")).toBool(false);
}

void setBrushDefaults(QJsonObject &mask, double size, double feather,
                      double flow, bool erase) {
    mask.insert(QStringLiteral("brushSize"), qBound(0.002, size, 0.5));
    mask.insert(QStringLiteral("brushFeather"), qBound(0.0, feather, 100.0));
    mask.insert(QStringLiteral("brushFlow"), qBound(1.0, flow, 100.0));
    mask.insert(QStringLiteral("brushErase"), erase);
}

QJsonObject makeStroke(double radius, double feather, double flow, bool erase,
                       const QVector<QPointF> &points) {
    QJsonObject stroke;
    stroke.insert(QStringLiteral("radius"), radius);
    stroke.insert(QStringLiteral("feather"), feather);
    stroke.insert(QStringLiteral("flow"), flow);
    stroke.insert(QStringLiteral("erase"), erase);
    QJsonArray flat;
    for (const QPointF &point : points) {
        flat.append(point.x());
        flat.append(point.y());
    }
    stroke.insert(QStringLiteral("points"), flat);
    return stroke;
}

void appendStroke(QJsonObject &mask, const QJsonObject &stroke) {
    QJsonArray strokes = mask.value(QStringLiteral("strokes")).toArray();
    strokes.append(stroke);
    mask.insert(QStringLiteral("strokes"), strokes);
}

void rasterize(const QJsonObject &mask, int w, int h, quint8 *out,
               int stride) {
    if (w <= 0 || h <= 0 || out == nullptr) return;
    if (!visible(mask)) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                out[(static_cast<size_t>(y) * w + x) * stride] = 0;
        return;
    }
    const QString type = typeOf(mask);
    if (type == QLatin1String(kTypeRadial)) {
        rasterizeRadial(mask, w, h, out, stride);
    } else if (type == QLatin1String(kTypeLinear)) {
        rasterizeLinear(mask, w, h, out, stride);
    } else if (type == QLatin1String(kTypeBrush)) {
        rasterizeBrush(mask, w, h, out, stride);
    } else {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                out[(static_cast<size_t>(y) * w + x) * stride] = 0;
        return;
    }
    if (invert(mask)) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                quint8 &cell = out[(static_cast<size_t>(y) * w + x) * stride];
                cell = static_cast<quint8>(255 - cell);
            }
    }
}

QByteArray rasterizeBank(const QJsonObject &localMasks, int w, int h) {
    QByteArray bank;
    if (w <= 0 || h <= 0) return bank;
    bank.fill(0, static_cast<qsizetype>(w) * h * kMaxSlots);
    auto *data = reinterpret_cast<quint8 *>(bank.data());
    for (int slot = 0; slot < kMaxSlots; ++slot) {
        const QJsonObject mask = localMasks.value(slotKey(slot)).toObject();
        if (mask.isEmpty()) continue;
        rasterize(mask, w, h, data + slot, kMaxSlots);
    }
    return bank;
}

QVector<QPointF> curvePoints(const QJsonObject &slot, int channel) {
    QVector<QPointF> points;
    const QJsonArray curves = slot.value(QStringLiteral("curves")).toArray();
    if (channel < 0 || channel >= curves.size()) return points;
    const QJsonArray list = curves[channel].toArray();
    points.reserve(list.size());
    for (const QJsonValue &entry : list) {
        const QJsonArray pair = entry.toArray();
        if (pair.size() == 2)
            points.append(QPointF(pair[0].toDouble(), pair[1].toDouble()));
    }
    return points;
}

bool curveChannelIdentity(const QJsonObject &slot, int channel) {
    const QVector<QPointF> points = curvePoints(slot, channel);
    if (points.isEmpty()) return true;
    return points == QVector<QPointF>({{0.0, 0.0}, {1.0, 1.0}});
}

bool curvesIdentity(const QJsonObject &slot) {
    for (int channel = 0; channel < 4; ++channel)
        if (!curveChannelIdentity(slot, channel)) return false;
    return true;
}

int hslValue(const QJsonObject &slot, int sector, int component) {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) return 0;
    const QJsonArray hsl = slot.value(QStringLiteral("hsl")).toArray();
    if (sector >= hsl.size()) return 0;
    const QJsonArray row = hsl[sector].toArray();
    if (component >= row.size()) return 0;
    return qBound(-100, qRound(row[component].toDouble()), 100);
}

} // namespace CustomMasks
