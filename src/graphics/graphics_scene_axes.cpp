// src/graphics/graphics_scene_axes.cpp
//
// Phase 2 GraphicsScene operations: Axes, NumericRuler, PolarAxes,
// TiledChartLayout, Text, Legend, ColorBar, ConstantLine, nice auto-ticks,
// yyaxis, subplot, tiledlayout/nexttile, hold/cla, and linkaxes.

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/graphics/figure_render.hpp>
#include <numkit/graphics/graphics_scene.hpp>
#include <numkit/value/error.hpp>
#include "layout_metrics.hpp"

namespace numkit::gfx {

namespace {

void buildNiceTicks(keel::f64 lo, keel::f64 hi, bool isLog,
                    keel::f64 axisPt, bool isHorizontal,
                    Value &ticksOut, Value &labelsOut, keel::Allocator *mr)
{
    keel::Array<keel::f64> tv(mr);
    if (isLog && lo > 0.0 && hi > lo) {
        const keel::i32 p0 = keel::as<keel::i32>(keel::ceil(keel::log10(lo) - 1e-12));
        const keel::i32 p1 = keel::as<keel::i32>(keel::floor(keel::log10(hi) + 1e-12));
        for (keel::i32 p = p0; p <= p1 && tv.size() < 32; ++p)
            tv.push_back(keel::pow(10.0, keel::as<keel::f64>(p)));
    } else if (hi > lo && keel::is_finite(lo) && keel::is_finite(hi)) {
        const keel::Array<keel::f64> generated =
            numkit::figrender::niceTicksForAxis(lo, hi, axisPt, isHorizontal);
        for (keel::f64 v : generated)
            tv.push_back(v);
    }
    ticksOut = Value::matrix(1, tv.size(), ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < tv.size(); ++i)
        ticksOut.doubleDataMut()[i] = tv[i];

    labelsOut = Value::cell(tv.size(), 1, mr);
    for (keel::usize i = 0; i < tv.size(); ++i)
        labelsOut.cellAt(i) = Value::fromString(keel::format("{:.6g}", tv[i]), mr);
}

Value makeVec4Local(keel::f64 a, keel::f64 b, keel::f64 c, keel::f64 d, keel::Allocator *mr)
{
    Value out = Value::matrix(1, 4, ValueType::DOUBLE, mr);
    out.doubleDataMut()[0] = a;
    out.doubleDataMut()[1] = b;
    out.doubleDataMut()[2] = c;
    out.doubleDataMut()[3] = d;
    return out;
}

Value makeVec3Local(keel::f64 a, keel::f64 b, keel::f64 c, keel::Allocator *mr)
{
    Value out = Value::matrix(1, 3, ValueType::DOUBLE, mr);
    out.doubleDataMut()[0] = a;
    out.doubleDataMut()[1] = b;
    out.doubleDataMut()[2] = c;
    return out;
}

void figureSizePx(const GraphicsScene &scene, NodeId anyId,
                  keel::f64 &figW, keel::f64 &figH, keel::Allocator *res)
{
    figW = 560.0;
    figH = 420.0;
    const NodeId figId = scene.containingFigure(anyId);
    if (figId != kInvalidNodeId) {
        const Value fp = scene.getProperty(figId, "Position", res);
        if (fp.isNumeric() && fp.numel() >= 4
            && fp.elemAsDouble(2) > 0.0 && fp.elemAsDouble(3) > 0.0) {
            figW = fp.elemAsDouble(2);
            figH = fp.elemAsDouble(3);
        }
    }
}

bool hasNonEmptyTextNode(const GraphicsScene &scene, NodeId textId, keel::Allocator *res)
{
    return textId != kInvalidNodeId && scene.findNode(textId) != nullptr
           && !scene.getProperty(textId, "String", res).toString().empty();
}

struct NodeFontInfo {
    keel::f64 pt = 10.0;
    keel::f64 px = 10.0 * layout::kPtToPx;
    bool bold = false;
    bool italic = false;
    keel::String family;
};

NodeFontInfo readNodeFontInfo(const GraphicsScene &scene, NodeId id, keel::Allocator *res)
{
    NodeFontInfo fi;
    fi.pt = scene.fontSizeInPoints(id, res);
    fi.px = fi.pt * layout::kPtToPx;
    if (scene.hasProperty(id, "FontName"))
        fi.family = scene.getProperty(id, "FontName", res).toString();
    if (scene.hasProperty(id, "FontWeight"))
        fi.bold = asciiEqualNoCase(scene.getProperty(id, "FontWeight", res).toString(), "bold");
    if (scene.hasProperty(id, "FontAngle"))
        fi.italic = asciiEqualNoCase(scene.getProperty(id, "FontAngle", res).toString(), "italic");
    return fi;
}

keel::f64 measureTickLabelsMaxWidthPx(const GraphicsScene &scene,
                                      NodeId id,
                                      const char *lblProp,
                                      const char *lblModeProp,
                                      const char *tickProp,
                                      const char *tickModeProp,
                                      const Value &limVal,
                                      keel::f64 estAxisPt,
                                      bool isHoriz,
                                      const NodeFontInfo &fi,
                                      keel::Allocator *res)
{
    auto measureRaw = [&](keel::StringRef raw) -> keel::f64 {
        const keel::String dec = numkit::figrender::detail::decodeTexToUtf8(raw);
        return numkit::figrender::detail::measureTextWidthPx(
            dec, fi.px, fi.bold, fi.italic, fi.family);
    };

    const bool lblManual = lblModeProp && scene.hasProperty(id, lblModeProp)
                           && asciiEqualNoCase(scene.getProperty(id, lblModeProp, res).toString(), "manual");
    if (lblManual && lblProp && scene.hasProperty(id, lblProp)) {
        const Value lv = scene.getProperty(id, lblProp, res);
        keel::f64 best = 0.0;
        if (lv.isCell() && lv.numel() > 0) {
            const keel::usize n = keel::min<keel::usize>(lv.numel(), 32u);
            for (keel::usize k = 0; k < n; ++k)
                best = keel::max(best, measureRaw(lv.cellAt(k).toString()));
            return keel::clamp(best, 0.0, 140.0);
        }
        if (lv.isChar() || lv.isString()) {
            const keel::String s = lv.toString();
            if (!s.empty())
                return keel::clamp(measureRaw(s), 0.0, 140.0);
        }
    }

    const bool tickManual = tickModeProp && scene.hasProperty(id, tickModeProp)
                            && asciiEqualNoCase(scene.getProperty(id, tickModeProp, res).toString(), "manual");
    if (tickManual && tickProp && scene.hasProperty(id, tickProp)) {
        const Value tv = scene.getProperty(id, tickProp, res);
        if (tv.isNumeric() && tv.numel() > 0) {
            keel::f64 best = 0.0;
            const keel::usize n = keel::min<keel::usize>(tv.numel(), 32u);
            for (keel::usize k = 0; k < n; ++k) {
                const keel::f64 v = tv.elemAsDouble(k);
                if (keel::is_finite(v))
                    best = keel::max(best, measureRaw(numkit::figrender::tickLabel(v)));
            }
            return keel::clamp(best, 0.0, 140.0);
        }
    }

    if (limVal.isNumeric() && limVal.numel() >= 2) {
        const keel::f64 lo = limVal.elemAsDouble(0);
        const keel::f64 hi = limVal.elemAsDouble(1);
        if (keel::is_finite(lo) && keel::is_finite(hi) && hi > lo) {
            const auto gen = numkit::figrender::niceTicksForAxis(lo, hi, estAxisPt, isHoriz);
            keel::f64 best = 0.0;
            for (keel::f64 v : gen)
                best = keel::max(best, measureRaw(numkit::figrender::tickLabel(v)));
            return keel::clamp(best, 0.0, 140.0);
        }
    }
    return measureRaw("100");
}

keel::f64 measureRightXTickOverhangPx(const GraphicsScene &scene,
                                      NodeId axId,
                                      keel::f64 estTileW,
                                      const NodeFontInfo &fi,
                                      keel::Allocator *res)
{
    const Value lm = scene.hasProperty(axId, "XLim") ? scene.getProperty(axId, "XLim", res) : Value();
    if (!lm.isNumeric() || lm.numel() < 2)
        return 0.0;
    const keel::f64 xLo = lm.elemAsDouble(0);
    const keel::f64 xHi = lm.elemAsDouble(1);
    if (!keel::is_finite(xLo) || !keel::is_finite(xHi) || !(xHi > xLo))
        return 0.0;

    keel::Array<keel::f64> ticks(res);
    const bool xTickManual = scene.hasProperty(axId, "XTickMode")
                             && asciiEqualNoCase(scene.getProperty(axId, "XTickMode", res).toString(), "manual");
    if (xTickManual && scene.hasProperty(axId, "XTick")) {
        const Value tv = scene.getProperty(axId, "XTick", res);
        if (tv.isNumeric()) {
            const keel::usize n = keel::min<keel::usize>(tv.numel(), 64u);
            for (keel::usize k = 0; k < n; ++k)
                ticks.push_back(tv.elemAsDouble(k));
        }
    } else {
        const auto gen = numkit::figrender::niceTicksForAxis(xLo, xHi, estTileW, true);
        for (keel::f64 v : gen)
            ticks.push_back(v);
    }
    if (ticks.empty())
        return 0.0;

    const bool xLblManual = scene.hasProperty(axId, "XTickLabelMode")
                            && asciiEqualNoCase(scene.getProperty(axId, "XTickLabelMode", res).toString(), "manual");
    const Value lv = (xLblManual && scene.hasProperty(axId, "XTickLabel"))
                         ? scene.getProperty(axId, "XTickLabel", res)
                         : Value();
    const bool xRev = scene.hasProperty(axId, "XDir")
                      && asciiEqualNoCase(scene.getProperty(axId, "XDir", res).toString(), "reverse");
    const keel::f64 rot = scene.hasProperty(axId, "XTickLabelRotation")
                              ? scene.getProperty(axId, "XTickLabelRotation", res).toScalar()
                              : 0.0;
    const keel::f64 eps = (xHi - xLo) * 1e-6;
    keel::f64 maxOver = 0.0;
    for (keel::usize k = 0; k < ticks.size(); ++k) {
        const keel::f64 v = ticks[k];
        if (!keel::is_finite(v) || v < xLo - eps || v > xHi + eps)
            continue;
        keel::f64 u = (v - xLo) / (xHi - xLo);
        if (xRev)
            u = 1.0 - u;
        keel::String lab = (lv.isCell() && k < lv.numel())
                               ? lv.cellAt(k).toString()
                               : numkit::figrender::tickLabel(v);
        const keel::f64 over = layout::tickLabelRightOverhangPx(
            lab, u, estTileW, fi.px, fi.bold, fi.italic, fi.family, rot);
        if (over > maxOver)
            maxOver = over;
    }
    return keel::clamp(maxOver, 0.0, 48.0);
}

struct OutsideColorBarMeasurement {
    bool active = false;
    keel::String loc;
    keel::f64 eastGapPx = layout::kColorBarGapPx;
    keel::f64 bodyWidthPx = 0.0;  // thick + ticks + label + outer pad (excluding gap)
    keel::f64 outerHeightPx = 0.0;
};

OutsideColorBarMeasurement measureOutsideColorBar(const GraphicsScene &scene,
                                                  NodeId axId,
                                                  keel::f64 estW,
                                                  keel::f64 estH,
                                                  keel::f64 rightXOverhangPx,
                                                  keel::Allocator *res)
{
    OutsideColorBarMeasurement out;
    const GraphicsNode *ax = scene.findNode(axId);
    if (!ax || ax->colorBarId == kInvalidNodeId)
        return out;
    const GraphicsNode *cb = scene.findNode(ax->colorBarId);
    if (!cb || asciiEqualNoCase(scene.getProperty(ax->colorBarId, "Visible", res).toString(), "off"))
        return out;

    keel::String cbLoc = scene.getProperty(ax->colorBarId, "Location", res).toString();
    cbLoc.to_ascii_lower_in_place();
    if (cbLoc.empty())
        cbLoc = keel::String::from("eastoutside", res);
    if (cbLoc.size() <= 7 || cbLoc.substr(cbLoc.size() - 7) != "outside")
        return out;

    const NodeFontInfo cbFi = readNodeFontInfo(scene, ax->colorBarId, res);
    const Value cbLim = scene.hasProperty(ax->colorBarId, "Limits")
                            ? scene.getProperty(ax->colorBarId, "Limits", res)
                            : scene.getProperty(axId, "CLim", res);
    const bool cbHoriz = (cbLoc == "northoutside" || cbLoc == "southoutside");
    const keel::f64 cbAxisPt = (cbHoriz ? estW : estH) / keel::max(0.6, cbFi.pt / 10.0);
    const keel::f64 cbTickW = measureTickLabelsMaxWidthPx(
        scene, ax->colorBarId, "TickLabels", "TickLabelsMode",
        "Ticks", "TicksMode", cbLim, cbAxisPt, cbHoriz, cbFi, res);

    keel::String cbTickDir(res);
    if (scene.hasProperty(ax->colorBarId, "TickDirection")) {
        cbTickDir = scene.getProperty(ax->colorBarId, "TickDirection", res).toString();
        cbTickDir.to_ascii_lower_in_place();
    }
    const keel::f64 outwardExtra = layout::colorBarOutwardTickExtraPx(cbTickDir);

    keel::f64 cbLblExtra = 0.0;
    if (hasNonEmptyTextNode(scene, cb->xLabelId, res)) {
        const GraphicsNode *ln = scene.findNode(cb->xLabelId);
        const bool customLblFs = ln && ln->fontSizeManual;
        const keel::f64 lblPt = customLblFs ? scene.fontSizeInPoints(cb->xLabelId, res) : cbFi.pt;
        cbLblExtra = layout::kColorBarLabelGapPx + lblPt * layout::kPtToPx;
    }

    out.active = true;
    out.loc = keel::move(cbLoc);
    out.eastGapPx = layout::kColorBarGapPx + rightXOverhangPx;
    out.bodyWidthPx = layout::kColorBarThickPx + layout::kColorBarTickTextGapPx
                      + outwardExtra + cbTickW + cbLblExtra + layout::kColorBarOuterPadPx;
    out.outerHeightPx = layout::kColorBarGapPx + layout::kColorBarThickPx
                        + layout::kColorBarTickTextGapPx + outwardExtra
                        + cbFi.px * 0.85 + cbLblExtra + layout::kColorBarOuterPadPx * 0.5;
    return out;
}

struct OutsideLegendMeasurement {
    bool active = false;
    keel::String loc;
    keel::f64 widthPx = 0.0;
    keel::f64 heightPx = 0.0;
};

OutsideLegendMeasurement measureOutsideLegend(const GraphicsScene &scene,
                                              NodeId axId,
                                              keel::Allocator *res)
{
    OutsideLegendMeasurement out;
    const GraphicsNode *ax = scene.findNode(axId);
    if (!ax || ax->legendId == kInvalidNodeId || scene.findNode(ax->legendId) == nullptr)
        return out;
    if (asciiEqualNoCase(scene.getProperty(ax->legendId, "Visible", res).toString(), "off"))
        return out;

    keel::String lgLoc = scene.getProperty(ax->legendId, "Location", res).toString();
    lgLoc.to_ascii_lower_in_place();
    if (lgLoc.size() <= 7 || lgLoc.substr(lgLoc.size() - 7) != "outside")
        return out;

    const NodeFontInfo lgFi = readNodeFontInfo(scene, ax->legendId, res);
    keel::usize nLab = 0;
    keel::f64 maxTw = 0.0;
    auto addEntry = [&](keel::StringRef raw) {
        const keel::String dec = numkit::figrender::detail::decodeTexToUtf8(raw);
        maxTw = keel::max(maxTw, numkit::figrender::detail::measureTextWidthPx(
                                     dec, lgFi.px, lgFi.bold, lgFi.italic, lgFi.family));
        ++nLab;
    };
    const Value strV = scene.getProperty(ax->legendId, "String", res);
    if (strV.isCell() && strV.numel() > 0) {
        for (keel::usize k = 0; k < strV.numel(); ++k)
            addEntry(strV.cellAt(k).toString());
    } else if (strV.isChar() || strV.isString()) {
        const keel::String s = strV.toString();
        if (!s.empty())
            addEntry(s);
    }
    if (nLab == 0) {
        nLab = 1;
        maxTw = numkit::figrender::detail::measureTextWidthPx("data1", lgFi.px, lgFi.bold, lgFi.italic, lgFi.family);
    }

    const keel::f64 capH = numkit::figrender::detail::fontCapHeightPx(
        lgFi.px, lgFi.bold, lgFi.italic, lgFi.family);
    const keel::f64 rowH = keel::max(capH * 1.65, 14.0);
    // Matches renderLegend geometry: padX(8) + swatch(28) + gap(7) + maxTw + padX(8) + margin(8).
    out.active = true;
    out.loc = keel::move(lgLoc);
    out.widthPx = 59.0 + maxTw;
    out.heightPx = 12.0 + keel::as<keel::f64>(nLab) * rowH + 12.0;
    return out;
}

layout::AxesDecorationMetrics measureAxesDecorations(const GraphicsScene &scene,
                                                     NodeId axId,
                                                     keel::f64 estW,
                                                     keel::f64 estH,
                                                     keel::Allocator *res)
{
    layout::AxesDecorationMetrics m;
    const GraphicsNode *ax = scene.findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
        return m;

    const NodeFontInfo fi = readNodeFontInfo(scene, axId, res);
    keel::f64 rightXOverhangPx = 0.0;

    if (ax->classId == ClassId::Axes) {
        const Value yLim = scene.hasProperty(axId, "YLim") ? scene.getProperty(axId, "YLim", res) : Value();
        const keel::f64 yTickW = measureTickLabelsMaxWidthPx(
            scene, axId, "YTickLabel", "YTickLabelMode",
            "YTick", "YTickMode", yLim, estH, false, fi, res);
        m.tightInsetPx.left = keel::max(18.0, layout::kAxisTickGapPx + yTickW);
        if (hasNonEmptyTextNode(scene, ax->yLabelId, res))
            m.tightInsetPx.left += 5.5 + scene.fontSizeInPoints(ax->yLabelId, res) * layout::kPtToPx * 1.03;

        m.tightInsetPx.bottom = 6.7 + fi.px;
        if (scene.hasProperty(axId, "XTickLabelRotation")) {
            const keel::f64 rot = keel::abs(scene.getProperty(axId, "XTickLabelRotation", res).toScalar());
            if (keel::is_finite(rot) && rot > 1.0) {
                const Value xLim = scene.hasProperty(axId, "XLim") ? scene.getProperty(axId, "XLim", res) : Value();
                const keel::f64 xTickW = measureTickLabelsMaxWidthPx(
                    scene, axId, "XTickLabel", "XTickLabelMode",
                    "XTick", "XTickMode", xLim, estW, true, fi, res);
                const keel::f64 rad = keel::min(rot, 90.0) * (keel::kPi / 180.0);
                m.tightInsetPx.bottom = keel::max(
                    m.tightInsetPx.bottom, 6.7 + xTickW * keel::sin(rad) + fi.px * 0.65);
            }
        }
        if (hasNonEmptyTextNode(scene, ax->xLabelId, res))
            m.tightInsetPx.bottom += 5.0 + scene.fontSizeInPoints(ax->xLabelId, res) * layout::kPtToPx * 1.01;

        m.tightInsetPx.top = fi.px * 0.5;
        if (hasNonEmptyTextNode(scene, ax->titleId, res)) {
            const keel::String tStr = scene.getProperty(ax->titleId, "String", res).toString();
            const bool hasTexScript = (tStr.find('^') != keel::kInvalidIndex
                                       || tStr.find('_') != keel::kInvalidIndex);
            m.tightInsetPx.top = keel::max(
                m.tightInsetPx.top,
                4.7 + scene.fontSizeInPoints(ax->titleId, res) * layout::kPtToPx
                    + (hasTexScript ? 3.5 : 0.0));
        }
        if (hasNonEmptyTextNode(scene, ax->subtitleId, res))
            m.tightInsetPx.top += 6.0 + scene.fontSizeInPoints(ax->subtitleId, res) * layout::kPtToPx * 0.85;

        rightXOverhangPx = measureRightXTickOverhangPx(scene, axId, estW, fi, res);
        m.tightInsetPx.right = rightXOverhangPx;

        if (ax->yAxisRightId != kInvalidNodeId) {
            const Value y2Lim = scene.hasProperty(ax->yAxisRightId, "Limits")
                                    ? scene.getProperty(ax->yAxisRightId, "Limits", res)
                                    : Value();
            const keel::f64 y2TickW = measureTickLabelsMaxWidthPx(
                scene, ax->yAxisRightId, "TickLabels", "TickLabelsMode",
                "TickValues", "TickValuesMode", y2Lim, estH, false, fi, res);
            m.tightInsetPx.right += keel::max(18.0, layout::kAxisTickGapPx + y2TickW);
            if (hasNonEmptyTextNode(scene, ax->yLabelRightId, res))
                m.tightInsetPx.right += 5.5 + scene.fontSizeInPoints(ax->yLabelRightId, res) * layout::kPtToPx * 1.03;
        }
    } else {
        m.tightInsetPx.left = 24.0;
        m.tightInsetPx.right = 24.0;
        m.tightInsetPx.bottom = 20.0;
        m.tightInsetPx.top = 20.0;
        if (hasNonEmptyTextNode(scene, ax->titleId, res))
            m.tightInsetPx.top = keel::max(
                m.tightInsetPx.top, 24.0 + scene.fontSizeInPoints(ax->titleId, res) * layout::kPtToPx * 0.85);
    }

    m.totalInsetPx = m.tightInsetPx;

    const OutsideColorBarMeasurement cb = measureOutsideColorBar(scene, axId, estW, estH, rightXOverhangPx, res);
    if (cb.active) {
        if (cb.loc == "eastoutside") {
            m.eastColorBarGapPx = cb.eastGapPx;
            m.totalInsetPx.right = keel::max(m.totalInsetPx.right, cb.eastGapPx + cb.bodyWidthPx);
        } else if (cb.loc == "westoutside") {
            m.totalInsetPx.left += layout::kColorBarGapPx + cb.bodyWidthPx;
        } else if (cb.loc == "southoutside") {
            m.totalInsetPx.bottom += cb.outerHeightPx;
        } else if (cb.loc == "northoutside") {
            m.totalInsetPx.top += cb.outerHeightPx;
        }
    }

    const OutsideLegendMeasurement lg = measureOutsideLegend(scene, axId, res);
    if (lg.active) {
        if (lg.loc == "northoutside")                             m.totalInsetPx.top += lg.heightPx;
        else if (lg.loc == "southoutside")                        m.totalInsetPx.bottom += lg.heightPx;
        else if (lg.loc.find("west") != keel::kInvalidIndex)      m.totalInsetPx.left += lg.widthPx;
        else                                                      m.totalInsetPx.right += lg.widthPx;
    }

    return m;
}

void syncColorBarPosition(GraphicsScene &scene,
                          NodeId axId,
                          keel::f64 x, keel::f64 y, keel::f64 w, keel::f64 h,
                          keel::f64 eastCbGapPx,
                          keel::f64 figW, keel::f64 figH,
                          keel::Allocator *res, keel::Allocator *mr)
{
    const GraphicsNode *ax = scene.findNode(axId);
    if (!ax || ax->colorBarId == kInvalidNodeId)
        return;
    GraphicsNode *cb = scene.findNode(ax->colorBarId);
    if (!cb)
        return;
    keel::String cbLoc = scene.getProperty(ax->colorBarId, "Location", res).toString();
    cbLoc.to_ascii_lower_in_place();
    if (cbLoc.empty())
        cbLoc = keel::String::from("eastoutside", res);
    const keel::f64 cbGapN = ((cbLoc == "eastoutside") ? eastCbGapPx : layout::kColorBarGapPx) / figW;
    const keel::f64 cbWN = layout::kColorBarThickPx / figW;
    const keel::f64 cbGapYN = layout::kColorBarGapPx / figH;
    const keel::f64 cbHN = layout::kColorBarThickPx / figH;
    Value cbPos;
    if (cbLoc == "westoutside")
        cbPos = makeVec4Local(keel::max(0.0, x - cbGapN - cbWN), y, cbWN, h, mr);
    else if (cbLoc == "southoutside")
        cbPos = makeVec4Local(x, keel::max(0.0, y - cbGapYN - cbHN), w, cbHN, mr);
    else if (cbLoc == "northoutside")
        cbPos = makeVec4Local(x, keel::min(1.0 - cbHN, y + h + cbGapYN), w, cbHN, mr);
    else
        cbPos = makeVec4Local(keel::min(1.0 - cbWN, x + w + cbGapN), y, cbWN, h, mr);
    cb->props.put(keel::String::from("Position", mr), keel::move(cbPos));
}

struct TiledGridGeometry {
    keel::f64 left = 0.0;
    keel::f64 bottom = 0.0;
    keel::f64 top = 1.0;
    keel::f64 totalW = 1.0;
    keel::f64 totalH = 1.0;
    keel::f64 tileW = 1.0;
    keel::f64 tileH = 1.0;
    keel::f64 gapX = 0.0;
    keel::f64 gapY = 0.0;
};

TiledGridGeometry solveTiledGridGeometry(keel::f64 figW, keel::f64 figH,
                                         keel::i32 rows, keel::i32 cols,
                                         keel::StringRef padStr, keel::StringRef spcStr,
                                         const layout::InsetsPx &outer,
                                         keel::f64 maxColGapInset,
                                         keel::f64 maxRowGapInset) noexcept
{
    keel::f64 padExtra = layout::kLoosePadExtraPx;
    keel::f64 minL = keel::min(0.13 * figW, 133.3);
    keel::f64 minR = keel::min(0.095 * figW, 133.3);
    keel::f64 minB = keel::min(0.11 * figH, 96.8);
    keel::f64 minT = keel::min(0.075 * figH, 66.0);
    if (asciiEqualNoCase(padStr, "compact")) {
        padExtra = layout::kCompactPadExtraPx;
        minL = keel::min(0.065 * figW, 80.0);
        minR = keel::min(0.055 * figW, 80.0);
        minB = keel::min(0.0533 * figH, 43.3);
        minT = keel::min(0.0375 * figH, 33.0);
    } else if (asciiEqualNoCase(padStr, "tight") || asciiEqualNoCase(padStr, "none")) {
        padExtra = 0.0;
        minL = 0.0; minR = 0.0; minB = 0.0; minT = 0.0;
    }

    const keel::f64 marginL = keel::max(minL, outer.left + padExtra);
    const keel::f64 marginR = keel::max(minR, outer.right + padExtra);
    const keel::f64 marginB = keel::max(minB, outer.bottom + padExtra);
    const keel::f64 marginT = keel::max(minT, outer.top + padExtra);

    keel::f64 gapXPx = 0.0;
    keel::f64 gapYPx = 0.0;
    if (cols > 1) {
        if (asciiEqualNoCase(spcStr, "none"))
            gapXPx = 0.0;
        else if (asciiEqualNoCase(spcStr, "tight"))
            gapXPx = maxColGapInset;
        else if (asciiEqualNoCase(spcStr, "compact"))
            gapXPx = keel::max(keel::min(0.07 * figW, 53.2), maxColGapInset + layout::kCompactPadExtraPx);
        else
            gapXPx = keel::max(keel::min(0.14 * figW, 106.4), maxColGapInset + layout::kLoosePadExtraPx);
    }
    if (rows > 1) {
        if (asciiEqualNoCase(spcStr, "none"))
            gapYPx = 0.0;
        else if (asciiEqualNoCase(spcStr, "tight"))
            gapYPx = maxRowGapInset;
        else if (asciiEqualNoCase(spcStr, "compact"))
            gapYPx = keel::max(keel::min(0.07 * figH, 32.7), maxRowGapInset + layout::kCompactPadExtraPx);
        else
            gapYPx = keel::max(keel::min(0.14 * figH, 61.6), maxRowGapInset + layout::kLoosePadExtraPx);
    }

    TiledGridGeometry g;
    g.left = keel::clamp(marginL / figW, 0.0, 0.45);
    const keel::f64 right = keel::clamp(1.0 - marginR / figW, g.left + 0.1, 1.0);
    g.bottom = keel::clamp(marginB / figH, 0.0, 0.45);
    g.top = keel::clamp(1.0 - marginT / figH, g.bottom + 0.1, 1.0);
    g.totalW = keel::max(0.1, right - g.left);
    g.totalH = keel::max(0.1, g.top - g.bottom);
    g.gapX = gapXPx / figW;
    g.gapY = gapYPx / figH;
    if (cols > 1)
        g.gapX = keel::min(g.gapX, g.totalW * 0.65 / keel::as<keel::f64>(cols - 1));
    if (rows > 1)
        g.gapY = keel::min(g.gapY, g.totalH * 0.65 / keel::as<keel::f64>(rows - 1));
    g.tileW = (g.totalW - keel::as<keel::f64>(cols - 1) * g.gapX) / keel::as<keel::f64>(cols);
    g.tileH = (g.totalH - keel::as<keel::f64>(rows - 1) * g.gapY) / keel::as<keel::f64>(rows);
    return g;
}

} // anonymous namespace

NodeId GraphicsScene::containingFigure(NodeId id) const noexcept
{
    NodeId cur = id;
    while (cur != kInvalidNodeId) {
        const GraphicsNode *n = findNode(cur);
        if (!n)
            return kInvalidNodeId;
        if (n->classId == ClassId::Figure)
            return cur;
        if (n->ownerAxesId != kInvalidNodeId)
            cur = n->ownerAxesId;
        else
            cur = n->parentId;
    }
    return kInvalidNodeId;
}

NodeId GraphicsScene::createAxes(NodeId parentId)
{
    NodeId actualParent = parentId;
    if (actualParent == kInvalidNodeId)
        actualParent = ensureCurrentFigure();
    const GraphicsNode *pn = findNode(actualParent);
    if (!pn || (pn->classId != ClassId::Figure && pn->classId != ClassId::TiledChartLayout)) {
        throw Error("axes: Parent must be a Figure or TiledChartLayout.",
                    0, 0, "axes", "", "numkit:graphics:InvalidParent");
    }

    const NodeId axId = allocateNode(ClassId::Axes, actualParent);
    // Owned sub-objects (not in ax.Children — matching reference engine).
    const NodeId xRuler = allocateNode(ClassId::NumericRuler, kInvalidNodeId);
    const NodeId yRuler = allocateNode(ClassId::NumericRuler, kInvalidNodeId);
    const NodeId zRuler = allocateNode(ClassId::NumericRuler, kInvalidNodeId);
    const NodeId titleId = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId subId   = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId xlId    = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId ylId    = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId zlId    = allocateNode(ClassId::Text, kInvalidNodeId);

    const keel::f64 axFsPt = fontSizeInPoints(axId, mr_);
    const Value axFn = getProperty(axId, "FontName", mr_);
    const Value axFw = getProperty(axId, "FontWeight", mr_);
    const Value axFa = getProperty(axId, "FontAngle", mr_);
    const keel::f64 tMult = getProperty(axId, "TitleFontSizeMultiplier", mr_).toScalar();
    const keel::f64 lMult = getProperty(axId, "LabelFontSizeMultiplier", mr_).toScalar();
    const Value tFw = getProperty(axId, "TitleFontWeight", mr_);
    const Value sFw = getProperty(axId, "SubtitleFontWeight", mr_);

    auto initRuler = [&](NodeId rid, char ch, NodeId lblId) {
        if (GraphicsNode *rn = findNode(rid)) {
            rn->ownerAxesId = axId;
            rn->rulerAxis = ch;
            rn->xLabelId = lblId; // store ruler's Label Text id here
            rn->props.put(keel::String::from("FontSize", mr_), Value::scalar(axFsPt, mr_));
            rn->props.put(keel::String::from("FontName", mr_), axFn);
            rn->props.put(keel::String::from("FontWeight", mr_), axFw);
            rn->props.put(keel::String::from("FontAngle", mr_), axFa);
        }
    };
    initRuler(xRuler, 'x', xlId);
    initRuler(yRuler, 'y', ylId);
    initRuler(zRuler, 'z', zlId);

    auto initLabel = [&](NodeId tid, keel::f64 mult, const Value &fwVal) {
        if (GraphicsNode *tn = findNode(tid)) {
            tn->ownerAxesId = axId;
            tn->parentId = axId;
            tn->fontSizeManual = false;
            tn->fontWeightManual = false;
            tn->props.put(keel::String::from("FontSize", mr_), Value::scalar(axFsPt * mult, mr_));
            tn->props.put(keel::String::from("FontName", mr_), axFn);
            tn->props.put(keel::String::from("FontWeight", mr_), fwVal);
            tn->props.put(keel::String::from("FontAngle", mr_), axFa);
        }
    };
    initLabel(titleId, tMult > 0.0 ? tMult : 1.1, tFw);
    initLabel(subId,   tMult > 0.0 ? tMult : 1.1, sFw);
    initLabel(xlId,    lMult > 0.0 ? lMult : 1.1, axFw);
    initLabel(ylId,    lMult > 0.0 ? lMult : 1.1, axFw);
    initLabel(zlId,    lMult > 0.0 ? lMult : 1.1, axFw);

    if (GraphicsNode *ax = findNode(axId)) {
        ax->xAxisId = xRuler;
        ax->yAxisId = yRuler;
        ax->zAxisId = zRuler;
        ax->titleId = titleId;
        ax->subtitleId = subId;
        ax->xLabelId = xlId;
        ax->yLabelId = ylId;
        ax->zLabelId = zlId;
    }

    setCurrentAxes(axId);
    return axId;
}

NodeId GraphicsScene::createPolarAxes(NodeId parentId)
{
    NodeId actualParent = parentId;
    if (actualParent == kInvalidNodeId)
        actualParent = ensureCurrentFigure();
    const GraphicsNode *pn = findNode(actualParent);
    if (!pn || (pn->classId != ClassId::Figure && pn->classId != ClassId::TiledChartLayout)) {
        throw Error("polaraxes: Parent must be a Figure or TiledChartLayout.",
                    0, 0, "polaraxes", "", "numkit:graphics:InvalidParent");
    }

    const NodeId paxId   = allocateNode(ClassId::PolarAxes, actualParent);
    const NodeId tRuler  = allocateNode(ClassId::NumericRuler, kInvalidNodeId);
    const NodeId rRuler  = allocateNode(ClassId::NumericRuler, kInvalidNodeId);
    const NodeId titleId = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId subId   = allocateNode(ClassId::Text, kInvalidNodeId);

    const keel::f64 paxFsPt = fontSizeInPoints(paxId, mr_);
    const Value paxFn = getProperty(paxId, "FontName", mr_);
    const Value paxFw = getProperty(paxId, "FontWeight", mr_);
    const Value paxFa = getProperty(paxId, "FontAngle", mr_);
    const keel::f64 tMult = getProperty(paxId, "TitleFontSizeMultiplier", mr_).toScalar();
    const Value tFw = getProperty(paxId, "TitleFontWeight", mr_);
    const Value sFw = getProperty(paxId, "SubtitleFontWeight", mr_);

    auto initPolarRuler = [&](NodeId rid, char ch) {
        if (GraphicsNode *rn = findNode(rid)) {
            rn->ownerAxesId = paxId;
            rn->rulerAxis = ch;
            rn->props.put(keel::String::from("FontSize", mr_), Value::scalar(paxFsPt, mr_));
            rn->props.put(keel::String::from("FontName", mr_), paxFn);
            rn->props.put(keel::String::from("FontWeight", mr_), paxFw);
            rn->props.put(keel::String::from("FontAngle", mr_), paxFa);
        }
    };
    initPolarRuler(tRuler, 't');
    initPolarRuler(rRuler, 'r');

    if (GraphicsNode *tn = findNode(titleId)) {
        tn->ownerAxesId = paxId;
        tn->parentId = paxId;
        tn->fontSizeManual = false;
        tn->fontWeightManual = false;
        tn->props.put(keel::String::from("FontSize", mr_), Value::scalar(paxFsPt * (tMult > 0.0 ? tMult : 1.1), mr_));
        tn->props.put(keel::String::from("FontName", mr_), paxFn);
        tn->props.put(keel::String::from("FontWeight", mr_), tFw);
        tn->props.put(keel::String::from("FontAngle", mr_), paxFa);
    }
    if (GraphicsNode *sn = findNode(subId)) {
        sn->ownerAxesId = paxId;
        sn->parentId = paxId;
        sn->fontSizeManual = false;
        sn->fontWeightManual = false;
        sn->props.put(keel::String::from("FontSize", mr_), Value::scalar(paxFsPt * (tMult > 0.0 ? tMult : 1.1), mr_));
        sn->props.put(keel::String::from("FontName", mr_), paxFn);
        sn->props.put(keel::String::from("FontWeight", mr_), sFw);
        sn->props.put(keel::String::from("FontAngle", mr_), paxFa);
    }
    if (GraphicsNode *pax = findNode(paxId)) {
        pax->xAxisId = tRuler; // ThetaAxis
        pax->yAxisId = rRuler; // RAxis
        pax->titleId = titleId;
        pax->subtitleId = subId;
    }
    setCurrentAxes(paxId);
    return paxId;
}

NodeId GraphicsScene::currentAxesId(NodeId figId) const noexcept
{
    const NodeId fid = (figId != kInvalidNodeId) ? figId : currentFigureId_;
    const GraphicsNode *fn = findNode(fid);
    if (!fn || fn->classId != ClassId::Figure)
        return kInvalidNodeId;
    if (findNode(fn->currentAxesId) != nullptr)
        return fn->currentAxesId;
    return kInvalidNodeId;
}

NodeId GraphicsScene::ensureCurrentAxes(NodeId figId)
{
    const NodeId fid = (figId != kInvalidNodeId) ? figId : ensureCurrentFigure();
    const NodeId existing = currentAxesId(fid);
    if (existing != kInvalidNodeId)
        return existing;
    return createAxes(fid);
}

void GraphicsScene::setCurrentAxes(NodeId axId)
{
    const GraphicsNode *ax = findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes)) {
        throw Error("CurrentAxes must be a valid Axes or PolarAxes handle.",
                    0, 0, "set", "", "numkit:graphics:InvalidAxesHandle");
    }
    const NodeId figId = containingFigure(axId);
    if (GraphicsNode *fn = findNode(figId)) {
        if (fn->currentAxesId != axId) {
            fn->currentAxesId = axId;
            fn->version = generation_ + 1;
            emitEvent(SceneEventKind::CurrentChanged, figId, axId, "CurrentAxes");
        }
        setCurrentFigure(figId);
    }
}

void GraphicsScene::updateCurrentAxesAfterRemoval(NodeId figId)
{
    GraphicsNode *fn = findNode(figId);
    if (!fn || fn->classId != ClassId::Figure)
        return;
    if (findNode(fn->currentAxesId) != nullptr)
        return;
    NodeId nextAx = kInvalidNodeId;
    for (keel::usize i = fn->children.size(); i > 0; --i) {
        const NodeId cid = fn->children[i - 1];
        const GraphicsNode *c = findNode(cid);
        if (!c) continue;
        if (c->classId == ClassId::Axes || c->classId == ClassId::PolarAxes) {
            nextAx = cid;
            break;
        }
        if (c->classId == ClassId::TiledChartLayout) {
            for (keel::usize j = c->children.size(); j > 0; --j) {
                const NodeId tcid = c->children[j - 1];
                const GraphicsNode *tc = findNode(tcid);
                if (tc && (tc->classId == ClassId::Axes || tc->classId == ClassId::PolarAxes)) {
                    nextAx = tcid;
                    break;
                }
            }
            if (nextAx != kInvalidNodeId) break;
        }
    }
    fn->currentAxesId = nextAx;
    emitEvent(SceneEventKind::CurrentChanged, figId, nextAx, "CurrentAxes");
}

void GraphicsScene::clearAxes(NodeId axId, bool resetProps)
{
    GraphicsNode *ax = findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
        return;
    keel::Array<NodeId> childCopy = ax->children.clone(mr_);
    for (NodeId cid : childCopy)
        deleteNode(cid, /*force=*/true);
    if (GraphicsNode *a2 = findNode(axId)) {
        a2->boundsValid = false;
        a2->boundsCValid = false;
        a2->boundsScannedCount = 0;
        a2->props.put(keel::String::from("ColorOrderIndex", mr_), Value::scalar(1.0, mr_));
        a2->props.put(keel::String::from("LineStyleOrderIndex", mr_), Value::scalar(1.0, mr_));
        a2->props.put(keel::String::from("NextSeriesIndex", mr_), Value::scalar(1.0, mr_));
        a2->version = generation_ + 1;
    }
    if (resetProps) {
        resetNode(axId);
        // Also clear label strings on reset.
        if (const GraphicsNode *a3 = findNode(axId)) {
            for (NodeId lid : {a3->titleId, a3->subtitleId, a3->xLabelId, a3->yLabelId, a3->zLabelId}) {
                if (GraphicsNode *ln = findNode(lid))
                    ln->props.remove("String");
            }
        }
    }
}

void GraphicsScene::setHoldMode(NodeId axId, keel::StringRef mode)
{
    const GraphicsNode *ax = findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
        return;
    const bool currentlyOn = isHoldOn(axId);
    keel::String nextPlot;
    if (asciiEqualNoCase(mode, "on") || asciiEqualNoCase(mode, "all")) {
        nextPlot = keel::String::from("add", mr_);
    } else if (asciiEqualNoCase(mode, "off")) {
        nextPlot = keel::String::from("replace", mr_);
    } else {
        // toggle
        nextPlot = keel::String::from(currentlyOn ? "replace" : "add", mr_);
    }
    setProperty(axId, "NextPlot", Value::fromString(nextPlot, mr_), mr_);
}

bool GraphicsScene::isHoldOn(NodeId axId) const noexcept
{
    const GraphicsNode *ax = findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
        return false;
    const Value np = getProperty(axId, "NextPlot", mr_);
    const keel::String s = np.toString();
    return asciiEqualNoCase(s, "add") || asciiEqualNoCase(s, "replacechildren");
}

void GraphicsScene::setYYAxisSide(NodeId axId, bool rightSide)
{
    GraphicsNode *ax = findNode(axId);
    if (!ax || ax->classId != ClassId::Axes)
        return;
    if (ax->yAxisRightId == kInvalidNodeId) {
        const NodeId rRuler = allocateNode(ClassId::NumericRuler, kInvalidNodeId);
        const NodeId rLbl   = allocateNode(ClassId::Text, kInvalidNodeId);
        const Value leftCol  = makeVec3Local(0.0, 0.447, 0.741, mr_);
        const Value rightCol = makeVec3Local(0.85, 0.325, 0.098, mr_);
        const keel::f64 axFsPt = fontSizeInPoints(axId, mr_);
        const keel::f64 lMult = getProperty(axId, "LabelFontSizeMultiplier", mr_).toScalar();
        const Value axFn = getProperty(axId, "FontName", mr_);
        const Value axFw = getProperty(axId, "FontWeight", mr_);
        const Value axFa = getProperty(axId, "FontAngle", mr_);
        if (GraphicsNode *rn = findNode(rRuler)) {
            rn->ownerAxesId = axId;
            rn->rulerAxis = 'Y';
            rn->xLabelId = rLbl;
            rn->props.put(keel::String::from("Color", mr_), rightCol);
            rn->props.put(keel::String::from("FontSize", mr_), Value::scalar(axFsPt, mr_));
            rn->props.put(keel::String::from("FontName", mr_), axFn);
            rn->props.put(keel::String::from("FontWeight", mr_), axFw);
            rn->props.put(keel::String::from("FontAngle", mr_), axFa);
        }
        if (GraphicsNode *ln = findNode(rLbl)) {
            ln->ownerAxesId = axId;
            ln->parentId = axId;
            ln->fontSizeManual = false;
            ln->fontWeightManual = false;
            ln->props.put(keel::String::from("FontSize", mr_), Value::scalar(axFsPt * (lMult > 0.0 ? lMult : 1.1), mr_));
            ln->props.put(keel::String::from("FontName", mr_), axFn);
            ln->props.put(keel::String::from("FontWeight", mr_), axFw);
            ln->props.put(keel::String::from("FontAngle", mr_), axFa);
            ln->props.put(keel::String::from("Color", mr_), rightCol);
        }
        if (GraphicsNode *ax2 = findNode(axId)) {
            ax2->yAxisRightId = rRuler;
            ax2->yLabelRightId = rLbl;
            ax2->props.put(keel::String::from("Box", mr_), Value::fromString("on", mr_));
            ax2->props.put(keel::String::from("YColor", mr_), leftCol);
            if (GraphicsNode *lr = findNode(ax2->yAxisId))
                lr->props.put(keel::String::from("Color", mr_), leftCol);
            if (GraphicsNode *ll = findNode(ax2->yLabelId))
                ll->props.put(keel::String::from("Color", mr_), leftCol);
        }
    }
    if (GraphicsNode *ax3 = findNode(axId)) {
        ax3->yyRightActive = rightSide;
        ax3->version = generation_ + 1;
        emitEvent(SceneEventKind::PropertyChanged, axId, kInvalidNodeId, "YAxis");
    }
}

NodeId GraphicsScene::createTiledLayout(NodeId figId, keel::i32 rows, keel::i32 cols)
{
    const NodeId fid = (figId != kInvalidNodeId) ? figId : ensureCurrentFigure();
    clearFigure(fid, false);
    const NodeId tlId = allocateNode(ClassId::TiledChartLayout, fid);
    const NodeId tId  = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId sId  = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId xlId = allocateNode(ClassId::Text, kInvalidNodeId);
    const NodeId ylId = allocateNode(ClassId::Text, kInvalidNodeId);

    for (NodeId lid : {tId, sId, xlId, ylId}) {
        if (GraphicsNode *ln = findNode(lid)) {
            ln->ownerAxesId = tlId;
            ln->parentId = tlId;
        }
    }
    if (GraphicsNode *tl = findNode(tlId)) {
        tl->titleId = tId;
        tl->subtitleId = sId;
        tl->xLabelId = xlId;
        tl->yLabelId = ylId;
        tl->nextTileIdx = 1;
        Value gs = Value::matrix(1, 2, ValueType::DOUBLE, mr_);
        gs.doubleDataMut()[0] = keel::as<keel::f64>(keel::max<keel::i32>(rows, 1));
        gs.doubleDataMut()[1] = keel::as<keel::f64>(keel::max<keel::i32>(cols, 1));
        tl->props.put(keel::String::from("GridSize", mr_), keel::move(gs));
    }
    return tlId;
}

NodeId GraphicsScene::nextTile(NodeId tlId, keel::i32 tileNum, keel::i32 rowSpan, keel::i32 colSpan)
{
    GraphicsNode *tl = findNode(tlId);
    if (!tl || tl->classId != ClassId::TiledChartLayout) {
        throw Error("nexttile: requires a valid TiledChartLayout.",
                    0, 0, "nexttile", "", "numkit:graphics:InvalidTiledLayout");
    }
    const keel::i32 chosen = (tileNum > 0) ? tileNum : tl->nextTileIdx;
    tl->nextTileIdx = chosen + 1;

    const Value gs = getProperty(tlId, "GridSize", mr_);
    const keel::i32 cols = keel::max<keel::i32>(1, keel::as<keel::i32>(gs.elemAsDouble(1)));
    const keel::i32 r0 = (chosen - 1) / cols;
    const keel::i32 c0 = (chosen - 1) % cols;

    const NodeId axId = createAxes(tlId);
    if (GraphicsNode *ax = findNode(axId)) {
        ax->tileRow = r0;
        ax->tileCol = c0;
        ax->tileRowSpan = keel::max<keel::i32>(1, rowSpan);
        ax->tileColSpan = keel::max<keel::i32>(1, colSpan);
        Value lo = Value::structure(mr_);
        lo.setField(0, "Tile", Value::scalar(keel::as<keel::f64>(chosen), mr_));
        Value sp = Value::matrix(1, 2, ValueType::DOUBLE, mr_);
        sp.doubleDataMut()[0] = keel::as<keel::f64>(ax->tileRowSpan);
        sp.doubleDataMut()[1] = keel::as<keel::f64>(ax->tileColSpan);
        lo.setField(0, "TileSpan", keel::move(sp));
        ax->props.put(keel::String::from("Layout", mr_), keel::move(lo));
    }
    relayoutTiledLayout(tlId, mr_);
    return axId;
}

void GraphicsScene::relayoutTiledLayout(NodeId tlId, keel::Allocator *mr)
{
    if (inTiledRelayout_)
        return;
    auto *res = mr ? mr : mr_;
    const GraphicsNode *tl = findNode(tlId);
    if (!tl || tl->classId != ClassId::TiledChartLayout)
        return;

    struct RelayoutGuard {
        bool &flag;
        explicit RelayoutGuard(bool &f) noexcept : flag(f) { flag = true; }
        ~RelayoutGuard() noexcept { flag = false; }
    } guard(inTiledRelayout_);

    const Value gs = getProperty(tlId, "GridSize", res);
    const keel::i32 rows = (gs.isNumeric() && gs.numel() >= 1)
                               ? keel::max<keel::i32>(1, keel::as<keel::i32>(gs.elemAsDouble(0)))
                               : 1;
    const keel::i32 cols = (gs.isNumeric() && gs.numel() >= 2)
                               ? keel::max<keel::i32>(1, keel::as<keel::i32>(gs.elemAsDouble(1)))
                               : 1;

    keel::f64 figW = 560.0, figH = 420.0;
    figureSizePx(*this, tlId, figW, figH, res);

    const keel::String padStr = getProperty(tlId, "Padding", res).toString();
    const keel::String spcStr = getProperty(tlId, "TileSpacing", res).toString();

    keel::f64 tlTitlePx = 0.0;
    if (hasNonEmptyTextNode(*this, tl->titleId, res)) {
        const GraphicsNode *tn = findNode(tl->titleId);
        const bool hasCustomFs = tn && tn->props.get("FontSize") != nullptr;
        const keel::f64 tPt = hasCustomFs ? fontSizeInPoints(tl->titleId, res)
                                          : layout::kTiledTitleDefaultPt;
        tlTitlePx += 7.0 + tPt * layout::kPtToPx;
    }
    if (hasNonEmptyTextNode(*this, tl->subtitleId, res))
        tlTitlePx += 6.0 + fontSizeInPoints(tl->subtitleId, res) * layout::kPtToPx;
    const keel::f64 tlXLabelPx = hasNonEmptyTextNode(*this, tl->xLabelId, res)
                                     ? (6.0 + fontSizeInPoints(tl->xLabelId, res) * layout::kPtToPx)
                                     : 0.0;
    const keel::f64 tlYLabelPx = hasNonEmptyTextNode(*this, tl->yLabelId, res)
                                     ? (6.0 + fontSizeInPoints(tl->yLabelId, res) * layout::kPtToPx)
                                     : 0.0;

    keel::Array<NodeId> tiles(res);
    for (NodeId cid : tl->children)
        tiles.push_back(cid);
    keel::Array<layout::AxesDecorationMetrics> tileMetrics(tiles.size(), layout::AxesDecorationMetrics{}, res);

    keel::Array<keel::f64> colMaxL(keel::as<keel::usize>(cols), 0.0, res);
    keel::Array<keel::f64> colMaxR(keel::as<keel::usize>(cols), 0.0, res);
    keel::Array<keel::f64> rowMaxT(keel::as<keel::usize>(rows), 0.0, res);
    keel::Array<keel::f64> rowMaxB(keel::as<keel::usize>(rows), 0.0, res);
    keel::Array<bool> colHasTile(keel::as<keel::usize>(cols), false, res);
    keel::Array<bool> rowHasTile(keel::as<keel::usize>(rows), false, res);

    const keel::f64 estTileW = keel::max(80.0, (figW - 120.0) / keel::as<keel::f64>(cols));
    const keel::f64 estTileH = keel::max(80.0, (figH - 120.0) / keel::as<keel::f64>(rows));

    // Stage 1: Measure per-tile decorative insets and aggregate per column/row.
    for (keel::usize ti = 0; ti < tiles.size(); ++ti) {
        const GraphicsNode *ax = findNode(tiles[ti]);
        if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
            continue;
        const keel::i32 r0 = keel::clamp<keel::i32>(ax->tileRow, 0, rows - 1);
        const keel::i32 c0 = keel::clamp<keel::i32>(ax->tileCol, 0, cols - 1);
        const keel::i32 rSpan = keel::clamp<keel::i32>(ax->tileRowSpan, 1, rows - r0);
        const keel::i32 cSpan = keel::clamp<keel::i32>(ax->tileColSpan, 1, cols - c0);

        tileMetrics[ti] = measureAxesDecorations(
            *this, tiles[ti],
            estTileW * keel::as<keel::f64>(cSpan),
            estTileH * keel::as<keel::f64>(rSpan), res);

        const keel::usize cStart = keel::as<keel::usize>(c0);
        const keel::usize cEnd = keel::as<keel::usize>(c0 + cSpan - 1);
        const keel::usize rStart = keel::as<keel::usize>(r0);
        const keel::usize rEnd = keel::as<keel::usize>(r0 + rSpan - 1);
        colMaxL[cStart] = keel::max(colMaxL[cStart], tileMetrics[ti].totalInsetPx.left);
        colMaxR[cEnd] = keel::max(colMaxR[cEnd], tileMetrics[ti].totalInsetPx.right);
        rowMaxT[rStart] = keel::max(rowMaxT[rStart], tileMetrics[ti].totalInsetPx.top);
        rowMaxB[rEnd] = keel::max(rowMaxB[rEnd], tileMetrics[ti].totalInsetPx.bottom);
        for (keel::usize c = cStart; c <= cEnd; ++c) colHasTile[c] = true;
        for (keel::usize r = rStart; r <= rEnd; ++r) rowHasTile[r] = true;
    }

    // Baseline tick insets for unfilled grid slots keep partial nexttile() stable.
    for (keel::usize c = 0; c < keel::as<keel::usize>(cols); ++c) {
        if (!colHasTile[c])
            colMaxL[c] = 24.4;
    }
    for (keel::usize r = 0; r < keel::as<keel::usize>(rows); ++r) {
        if (!rowHasTile[r]) {
            rowMaxB[r] = 17.1;
            rowMaxT[r] = 6.7;
        }
    }

    // Stage 2: Solve grid geometry from outer margins and inter-tile gap insets.
    const layout::InsetsPx outer{
        colMaxL[0] + tlYLabelPx,
        rowMaxB[keel::as<keel::usize>(rows - 1)] + tlXLabelPx,
        colMaxR[keel::as<keel::usize>(cols - 1)],
        rowMaxT[0] + tlTitlePx,
    };
    keel::f64 maxColGapInset = 0.0;
    for (keel::usize c = 0; c + 1 < keel::as<keel::usize>(cols); ++c)
        maxColGapInset = keel::max(maxColGapInset, colMaxR[c] + colMaxL[c + 1]);
    keel::f64 maxRowGapInset = 0.0;
    for (keel::usize r = 0; r + 1 < keel::as<keel::usize>(rows); ++r)
        maxRowGapInset = keel::max(maxRowGapInset, rowMaxB[r] + rowMaxT[r + 1]);

    const TiledGridGeometry grid = solveTiledGridGeometry(
        figW, figH, rows, cols, padStr, spcStr, outer, maxColGapInset, maxRowGapInset);

    if (GraphicsNode *tlMut = findNode(tlId)) {
        tlMut->props.put(keel::String::from("InnerPosition", mr_),
                         makeVec4Local(grid.left, grid.bottom, grid.totalW, grid.totalH, mr_));
    }

    // Stage 3: Apply normalized tile positions, OuterPosition, ColorBar.Position, and ticks.
    for (keel::usize ti = 0; ti < tiles.size(); ++ti) {
        const NodeId axId = tiles[ti];
        GraphicsNode *ax = findNode(axId);
        if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
            continue;
        const keel::i32 r0 = keel::clamp<keel::i32>(ax->tileRow, 0, rows - 1);
        const keel::i32 c0 = keel::clamp<keel::i32>(ax->tileCol, 0, cols - 1);
        const keel::i32 rSpan = keel::clamp<keel::i32>(ax->tileRowSpan, 1, rows - r0);
        const keel::i32 cSpan = keel::clamp<keel::i32>(ax->tileColSpan, 1, cols - c0);

        const keel::f64 x = grid.left + keel::as<keel::f64>(c0) * (grid.tileW + grid.gapX);
        const keel::f64 w = keel::max(0.02, keel::as<keel::f64>(cSpan) * grid.tileW
                                                + keel::as<keel::f64>(cSpan - 1) * grid.gapX);
        const keel::f64 h = keel::max(0.02, keel::as<keel::f64>(rSpan) * grid.tileH
                                                + keel::as<keel::f64>(rSpan - 1) * grid.gapY);
        const keel::f64 y = keel::max(0.01, grid.top - keel::as<keel::f64>(r0 + rSpan) * grid.tileH
                                                - keel::as<keel::f64>(r0 + rSpan - 1) * grid.gapY);

        const Value pos = makeVec4Local(x, y, w, h, mr_);
        const layout::InsetsPx &tin = tileMetrics[ti].tightInsetPx;
        const keel::f64 ox = keel::max(0.0, x - tin.left / figW);
        const keel::f64 oy = keel::max(0.0, y - tin.bottom / figH);
        const keel::f64 ow = keel::min(1.0 - ox, (x + w + tin.right / figW) - ox);
        const keel::f64 oh = keel::min(1.0 - oy, (y + h + tin.top / figH) - oy);
        const Value outerPos = makeVec4Local(ox, oy, keel::max(w, ow), keel::max(h, oh), mr_);

        ax->hasBasePos = false;
        ax->props.put(keel::String::from("Position", mr_), pos);
        ax->props.put(keel::String::from("InnerPosition", mr_), pos);
        ax->props.put(keel::String::from("OuterPosition", mr_), outerPos);

        syncColorBarPosition(*this, axId, x, y, w, h,
                             tileMetrics[ti].eastColorBarGapPx, figW, figH, res, mr_);

        if (ax->classId == ClassId::Axes) {
            if (!ax->children.empty())
                recomputeAxesAutoLimits(axId, res);
            else {
                recomputeAutoTicksForAxis(axId, 'x', res);
                recomputeAutoTicksForAxis(axId, 'y', res);
            }
        }
    }
}

NodeId GraphicsScene::createOrActivateSubplot(NodeId figId, keel::i32 m, keel::i32 n, keel::ArrayRef<keel::i32> pList)
{
    if (m < 1 || n < 1 || pList.empty()) {
        throw Error("subplot: index out of range for m-by-n grid.",
                    0, 0, "subplot", "", "numkit:graphics:InvalidSubplot");
    }
    keel::i32 rowMin = m, rowMax = -1, colMin = n, colMax = -1;
    for (keel::i32 p : pList) {
        if (p < 1 || p > m * n) {
            throw Error("subplot: index out of range for m-by-n grid.",
                        0, 0, "subplot", "", "numkit:graphics:InvalidSubplot");
        }
        const keel::i32 r = (p - 1) / n;
        const keel::i32 c = (p - 1) % n;
        rowMin = keel::min(rowMin, r);
        rowMax = keel::max(rowMax, r);
        colMin = keel::min(colMin, c);
        colMax = keel::max(colMax, c);
    }

    // Reference default axes geometry & subplot inset ratios:
    // def_pos = [0.13, 0.11, 0.775, 0.815], inset = [0.20, 0.18, 0.04, 0.10]
    constexpr keel::f64 kDefLeft = 0.13;
    constexpr keel::f64 kDefBottom = 0.11;
    constexpr keel::f64 kDefW = 0.775;
    constexpr keel::f64 kDefH = 0.815;
    constexpr keel::f64 kXInset = 0.24; // 0.20 + 0.04
    constexpr keel::f64 kYInset = 0.28; // 0.18 + 0.10
    const keel::f64 colStep = kDefW / (keel::as<keel::f64>(n) - kXInset);
    const keel::f64 tileW = colStep * (1.0 - kXInset);
    const keel::f64 rowStep = kDefH / (keel::as<keel::f64>(m) - kYInset);
    const keel::f64 tileH = rowStep * (1.0 - kYInset);
    const keel::f64 left = kDefLeft + keel::as<keel::f64>(colMin) * colStep;
    const keel::f64 right = kDefLeft + keel::as<keel::f64>(colMax) * colStep + tileW;
    const keel::f64 bottom = kDefBottom + keel::as<keel::f64>(m - 1 - rowMax) * rowStep;
    const keel::f64 top = kDefBottom + keel::as<keel::f64>(m - 1 - rowMin) * rowStep + tileH;
    const keel::f64 width = right - left;
    const keel::f64 height = top - bottom;

    const NodeId fid = (figId != kInvalidNodeId) ? figId : ensureCurrentFigure();
    const keel::i32 primaryP = pList[0];
    // Reuse existing axes at exact matching (m, n, p) or identical position if present.
    if (const GraphicsNode *fn = findNode(fid)) {
        for (NodeId cid : fn->children) {
            const GraphicsNode *c = findNode(cid);
            if (!c || (c->classId != ClassId::Axes && c->classId != ClassId::PolarAxes))
                continue;
            if (pList.size() == 1 && c->subplotRows == m && c->subplotCols == n && c->subplotIdx == primaryP) {
                setCurrentAxes(cid);
                return cid;
            }
            if (const Value *ep = c->props.get("Position"); ep && ep->isNumeric() && ep->numel() == 4) {
                if (keel::abs(ep->elemAsDouble(0) - left) < 1e-6
                    && keel::abs(ep->elemAsDouble(1) - bottom) < 1e-6
                    && keel::abs(ep->elemAsDouble(2) - width) < 1e-6
                    && keel::abs(ep->elemAsDouble(3) - height) < 1e-6) {
                    setCurrentAxes(cid);
                    return cid;
                }
            }
        }
    }

    // Delete any existing Axes/PolarAxes in this figure whose Position strictly overlaps
    // the new subplot rectangle (matches reference subplot replacement behavior).
    if (const GraphicsNode *fn = findNode(fid)) {
        keel::Array<NodeId> toDelete(mr_);
        for (NodeId cid : fn->children) {
            const GraphicsNode *c = findNode(cid);
            if (!c || (c->classId != ClassId::Axes && c->classId != ClassId::PolarAxes))
                continue;
            const Value ep = getProperty(cid, "Position", mr_);
            if (ep.isNumeric() && ep.numel() == 4) {
                const keel::f64 el = ep.elemAsDouble(0);
                const keel::f64 eb = ep.elemAsDouble(1);
                const keel::f64 er = el + ep.elemAsDouble(2);
                const keel::f64 et = eb + ep.elemAsDouble(3);
                constexpr keel::f64 kEps = 1e-4;
                const bool overlapX = (el + kEps < right) && (left + kEps < er);
                const bool overlapY = (eb + kEps < top) && (bottom + kEps < et);
                if (overlapX && overlapY)
                    toDelete.push_back(cid);
            }
        }
        for (NodeId did : toDelete)
            deleteNode(did, true);
    }

    const NodeId axId = createAxes(fid);
    if (GraphicsNode *ax = findNode(axId)) {
        ax->subplotRows = m;
        ax->subplotCols = n;
        ax->subplotIdx = (pList.size() == 1) ? primaryP : 0;
        const keel::f64 axFsPt = fontSizeInPoints(axId, mr_);
        const keel::f64 fontInsetH = (m > 1 && axFsPt > 10.0)
                                         ? keel::min(height * 0.15, (axFsPt - 10.0) * 0.0026)
                                         : 0.0;
        const Value pos = makeVec4Local(left, bottom, width, height - fontInsetH, mr_);
        ax->props.put(keel::String::from("Position", mr_), pos);
        ax->props.put(keel::String::from("InnerPosition", mr_), pos);
        ax->props.put(keel::String::from("OuterPosition", mr_), pos);
    }
    recomputeAutoTicksForAxis(axId, 'x', mr_);
    recomputeAutoTicksForAxis(axId, 'y', mr_);
    return axId;
}

NodeId GraphicsScene::createOrActivateSubplot(NodeId figId, keel::i32 m, keel::i32 n, keel::i32 p)
{
    return createOrActivateSubplot(figId, m, n, keel::ArrayRef<keel::i32>(&p, 1));
}

NodeId GraphicsScene::createText(NodeId parentId, keel::f64 x, keel::f64 y, keel::f64 z, keel::StringRef str)
{
    const NodeId pid = (parentId != kInvalidNodeId) ? parentId : ensureCurrentAxes();
    const NodeId tid = allocateNode(ClassId::Text, pid);
    if (GraphicsNode *tn = findNode(tid)) {
        tn->props.put(keel::String::from("Position", mr_), makeVec3Local(x, y, z, mr_));
        tn->props.put(keel::String::from("String", mr_), Value::fromString(str, mr_));
    }
    return tid;
}

NodeId GraphicsScene::setLabelText(NodeId ownerId, keel::StringRef slot, keel::StringRef str)
{
    const GraphicsNode *ow = findNode(ownerId);
    if (!ow)
        return kInvalidNodeId;
    NodeId targetId = kInvalidNodeId;
    if (ow->classId == ClassId::HeatmapChart) {
        if (asciiEqualNoCase(slot, "title"))       setProperty(ownerId, "Title", Value::fromString(str, mr_), mr_);
        else if (asciiEqualNoCase(slot, "xlabel")) setProperty(ownerId, "XLabel", Value::fromString(str, mr_), mr_);
        else if (asciiEqualNoCase(slot, "ylabel")) setProperty(ownerId, "YLabel", Value::fromString(str, mr_), mr_);
        return ownerId;
    }
    if (ow->classId == ClassId::ColorBar) {
        if (asciiEqualNoCase(slot, "ylabel") || asciiEqualNoCase(slot, "xlabel")
            || asciiEqualNoCase(slot, "title")) {
            targetId = ow->xLabelId;
        }
    } else if (asciiEqualNoCase(slot, "title"))    targetId = ow->titleId;
    else if (asciiEqualNoCase(slot, "subtitle")) targetId = ow->subtitleId;
    else if (asciiEqualNoCase(slot, "xlabel"))   targetId = ow->xLabelId;
    else if (asciiEqualNoCase(slot, "ylabel"))   targetId = (ow->yyRightActive && ow->yLabelRightId != kInvalidNodeId) ? ow->yLabelRightId : ow->yLabelId;
    else if (asciiEqualNoCase(slot, "zlabel"))   targetId = ow->zLabelId;
    if (targetId == kInvalidNodeId)
        return kInvalidNodeId;
    setProperty(targetId, "String", Value::fromString(str, mr_), mr_);
    if (ow->classId == ClassId::TiledChartLayout && asciiEqualNoCase(slot, "title"))
        relayoutTiledLayout(ownerId, mr_);
    if ((ow->classId == ClassId::Axes || ow->classId == ClassId::PolarAxes)
        && (asciiEqualNoCase(slot, "title") || asciiEqualNoCase(slot, "subtitle"))) {
        const NodeId figId = containingFigure(ownerId);
        if (const GraphicsNode *fn = findNode(figId); fn && fn->titleId != kInvalidNodeId)
            adjustSubplotsForSuperTitle(figId, mr_);
    }
    return targetId;
}

void GraphicsScene::adjustSubplotsForSuperTitle(NodeId figId, keel::Allocator *mr)
{
    auto *res = mr ? mr : mr_;
    const GraphicsNode *fn = findNode(figId);
    if (!fn || fn->classId != ClassId::Figure || fn->titleId == kInvalidNodeId || !findNode(fn->titleId))
        return;
    if (getProperty(fn->titleId, "String", res).toString().empty())
        return;

    keel::f64 figH = 420.0;
    const Value fp = getProperty(figId, "Position", res);
    if (fp.isNumeric() && fp.numel() >= 4 && fp.elemAsDouble(3) > 0.0)
        figH = fp.elemAsDouble(3);

    keel::Array<NodeId> subplots(res);
    keel::f64 maxTop = 0.0;
    keel::f64 maxTopTitleBlockPx = 0.0;
    bool anyUnshrunk = false;
    for (NodeId cid : fn->children) {
        const GraphicsNode *ch = findNode(cid);
        if (!ch || (ch->classId != ClassId::Axes && ch->classId != ClassId::PolarAxes))
            continue;
        if (ch->subplotRows <= 0 || ch->subplotCols <= 0)
            continue;
        subplots.push_back(cid);
        if (!ch->sgShrunk)
            anyUnshrunk = true;
        const Value pos = getProperty(cid, "Position", res);
        if (pos.isNumeric() && pos.numel() >= 4) {
            const keel::f64 top = pos.elemAsDouble(1) + pos.elemAsDouble(3);
            if (top > maxTop)
                maxTop = top;
            if (top > 0.85) {
                keel::f64 blk = 0.0;
                const bool hasT = ch->titleId != kInvalidNodeId && findNode(ch->titleId)
                                  && !getProperty(ch->titleId, "String", res).toString().empty();
                const bool hasS = ch->subtitleId != kInvalidNodeId && findNode(ch->subtitleId)
                                  && !getProperty(ch->subtitleId, "String", res).toString().empty();
                if (hasT) blk += fontSizeInPoints(ch->titleId, res) * (4.0 / 3.0) + 7.0;
                if (hasS) blk += fontSizeInPoints(ch->subtitleId, res) * (4.0 / 3.0) + 9.0;
                if (blk > maxTopTitleBlockPx)
                    maxTopTitleBlockPx = blk;
            }
        }
    }
    if (subplots.empty() || !anyUnshrunk)
        return;

    const keel::f64 topSpacePx = (1.0 - maxTop) * figH;
    // Only compact subplot vertical positions when top subplot title/subtitle block would
    // invade the figure super-title banner (e.g. title + subtitle or oversized title).
    if (maxTopTitleBlockPx <= topSpacePx)
        return;

    constexpr keel::f64 kYScale = 0.925;
    constexpr keel::f64 kHScale = 0.903;
    for (NodeId axId : subplots) {
        GraphicsNode *ax = findNode(axId);
        if (!ax || ax->sgShrunk)
            continue;
        ax->sgShrunk = true;
        if (ax->hasBasePos) {
            ax->basePos[1] *= kYScale;
            ax->basePos[3] *= kHScale;
            adjustAxesPositionForDecorations(axId, res);
        } else {
            const Value cur = getProperty(axId, "Position", res);
            if (cur.isNumeric() && cur.numel() >= 4) {
                const Value adj = makeVec4Local(
                    cur.elemAsDouble(0), cur.elemAsDouble(1) * kYScale,
                    cur.elemAsDouble(2), cur.elemAsDouble(3) * kHScale, mr_);
                ax->props.put(keel::String::from("Position", mr_), adj);
                ax->props.put(keel::String::from("InnerPosition", mr_), adj);
                ax->props.put(keel::String::from("OuterPosition", mr_), adj);
                recomputeAutoTicksForAxis(axId, 'x', res);
                recomputeAutoTicksForAxis(axId, 'y', res);
            }
        }
    }
}

void GraphicsScene::refreshAutoLegendString(NodeId axId, keel::Allocator *mr)
{
    auto *res = mr ? mr : mr_;
    const GraphicsNode *ax = findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
        return;
    GraphicsNode *lg = findNode(ax->legendId);
    if (!lg || !lg->legendAutoString)
        return;

    keel::Array<keel::String> names(res);
    keel::usize autoIdx = 1;
    for (keel::usize ci = 0; ci < ax->children.size(); ++ci) {
        const NodeId cid = ax->children[ci];
        const GraphicsNode *ch = findNode(cid);
        if (!ch || !isChartClass(ch->classId)
            || ch->classId == ClassId::Text
            || ch->classId == ClassId::Image
            || ch->classId == ClassId::ConstantLine)
            continue;
        if (asciiEqualNoCase(getProperty(cid, "Visible", res).toString(), "off"))
            continue;
        if (asciiEqualNoCase(getProperty(cid, "HandleVisibility", res).toString(), "off"))
            continue;
        keel::String dn = hasProperty(cid, "DisplayName")
                              ? getProperty(cid, "DisplayName", res).toString()
                              : keel::String(res);
        if (dn.empty())
            dn = keel::format("data{}", autoIdx);
        ++autoIdx;
        names.push_back(keel::move(dn));
    }
    Value c = Value::cell(1, names.size(), mr_);
    for (keel::usize i = 0; i < names.size(); ++i)
        c.cellAt(i) = Value::fromString(names[i], mr_);
    lg->props.put(keel::String::from("String", mr_), keel::move(c));
}

void GraphicsScene::adjustAxesPositionForDecorations(NodeId axId, keel::Allocator *mr)
{
    auto *res = mr ? mr : mr_;
    GraphicsNode *ax = findNode(axId);
    if (!ax || ax->classId != ClassId::Axes)
        return;

    // Tiles inside a TiledChartLayout have their decorations accounted for
    // jointly across columns/rows by relayoutTiledLayout (no double-shrink).
    if (ax->parentId != kInvalidNodeId) {
        if (const GraphicsNode *pn = findNode(ax->parentId);
            pn && pn->classId == ClassId::TiledChartLayout) {
            if (!inTiledRelayout_)
                relayoutTiledLayout(ax->parentId, res);
            return;
        }
    }

    keel::f64 figW = 560.0, figH = 420.0;
    figureSizePx(*this, axId, figW, figH, res);

    const Value curPos = getProperty(axId, "Position", res);
    keel::f64 baseL = 0.13, baseB = 0.11, baseW = 0.775, baseH = 0.815;
    if (ax->hasBasePos) {
        baseL = ax->basePos[0]; baseB = ax->basePos[1];
        baseW = ax->basePos[2]; baseH = ax->basePos[3];
    } else if (curPos.isNumeric() && curPos.numel() >= 4) {
        baseL = curPos.elemAsDouble(0); baseB = curPos.elemAsDouble(1);
        baseW = curPos.elemAsDouble(2); baseH = curPos.elemAsDouble(3);
    }

    const NodeFontInfo axFi = readNodeFontInfo(*this, axId, res);
    const keel::f64 rightXOverhangPx = measureRightXTickOverhangPx(*this, axId, baseW * figW, axFi, res);
    const OutsideColorBarMeasurement cb = measureOutsideColorBar(
        *this, axId, baseW * figW, baseH * figH, rightXOverhangPx, res);
    const OutsideLegendMeasurement lg = measureOutsideLegend(*this, axId, res);

    if (!cb.active && !lg.active) {
        if (!ax->hasBasePos)
            return;
        const Value restored = makeVec4Local(ax->basePos[0], ax->basePos[1], ax->basePos[2], ax->basePos[3], mr_);
        ax->props.put(keel::String::from("Position", mr_), restored);
        ax->props.put(keel::String::from("InnerPosition", mr_), restored);
        ax->hasBasePos = false;
        recomputeAutoTicksForAxis(axId, 'x', res);
        recomputeAutoTicksForAxis(axId, 'y', res);
        return;
    }

    if (!ax->hasBasePos) {
        if (!curPos.isNumeric() || curPos.numel() < 4)
            return;
        ax->basePos[0] = baseL; ax->basePos[1] = baseB;
        ax->basePos[2] = baseW; ax->basePos[3] = baseH;
        ax->hasBasePos = true;
    }

    keel::f64 l = ax->basePos[0];
    keel::f64 b = ax->basePos[1];
    keel::f64 w = ax->basePos[2];
    keel::f64 h = ax->basePos[3];
    const bool isDefaultFullWidth = (keel::abs(l - 0.13) < 0.015 && keel::abs(w - 0.775) < 0.015);

    if (cb.active) {
        const keel::f64 cbResX = ((cb.loc == "eastoutside" ? cb.eastGapPx : layout::kColorBarGapPx)
                                  + cb.bodyWidthPx) / figW;
        const keel::f64 cbResY = cb.outerHeightPx / figH;
        if (cb.loc == "eastoutside") {
            if (isDefaultFullWidth) {
                l -= 0.010;
                w -= keel::max(0.02, cbResX - 0.010);
            } else {
                w -= cbResX;
            }
        } else if (cb.loc == "westoutside") {
            l += cbResX;
            w -= cbResX;
        } else if (cb.loc == "southoutside") {
            b += cbResY;
            h -= cbResY;
        } else if (cb.loc == "northoutside") {
            h -= cbResY;
        }
    }

    if (lg.active) {
        const bool hasTitle = hasNonEmptyTextNode(*this, ax->titleId, res);
        if (lg.loc == "northoutside") {
            h -= (lg.heightPx + (hasTitle ? 12.0 : 4.0)) / figH;
        } else if (lg.loc == "southoutside") {
            const keel::f64 resY = (lg.heightPx + 24.0) / figH;
            b += resY;
            h -= resY;
        } else if (lg.loc.find("west") != keel::kInvalidIndex) {
            const keel::f64 resX = (lg.widthPx + 6.0) / figW;
            l += resX;
            w -= resX;
        } else {
            const keel::f64 resX = lg.widthPx / figW;
            if (isDefaultFullWidth && !cb.active) {
                l -= 0.016;
                w -= keel::max(0.02, resX - 0.016);
            } else {
                w -= resX;
            }
        }
    }

    w = keel::max(0.05, w);
    h = keel::max(0.05, h);
    const Value adj = makeVec4Local(l, b, w, h, mr_);
    ax->props.put(keel::String::from("Position", mr_), adj);
    ax->props.put(keel::String::from("InnerPosition", mr_), adj);
    if (cb.active)
        syncColorBarPosition(*this, axId, l, b, w, h, cb.eastGapPx, figW, figH, res, mr_);
    recomputeAutoTicksForAxis(axId, 'x', res);
    recomputeAutoTicksForAxis(axId, 'y', res);
}

NodeId GraphicsScene::createOrUpdateLegend(NodeId axId, keel::ArrayRef<keel::String> labels)
{
    GraphicsNode *ax = findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
        throw Error("legend: requires a valid Axes or PolarAxes.", 0, 0, "legend", "", "numkit:graphics:InvalidAxesHandle");

    const NodeId figId = containingFigure(axId);
    NodeId lgId = ax->legendId;
    if (findNode(lgId) == nullptr) {
        const keel::f64 axFsPt = fontSizeInPoints(axId, mr_);
        const Value axFn = getProperty(axId, "FontName", mr_);
        const Value axFw = getProperty(axId, "FontWeight", mr_);
        const Value axFa = getProperty(axId, "FontAngle", mr_);
        auto hasExplicitAncestorDefault = [&](keel::StringRef propKey) -> bool {
            NodeId cur = figId;
            while (cur != kInvalidNodeId) {
                const GraphicsNode *cn = findNode(cur);
                if (!cn) break;
                if (cn->defaults.get(propKey) != nullptr) return true;
                cur = cn->parentId;
            }
            return false;
        };
        lgId = allocateNode(ClassId::Legend, figId);
        const NodeId tId = allocateNode(ClassId::Text, kInvalidNodeId);
        if (GraphicsNode *tn = findNode(tId)) {
            tn->ownerAxesId = lgId;
            tn->parentId = lgId;
        }
        if (GraphicsNode *ln = findNode(lgId)) {
            ln->ownerAxesId = axId;
            ln->titleId = tId;
            ln->legendAutoString = true;
            ln->fontSizeManual = false;
            ln->fontWeightManual = false;
            if (!hasExplicitAncestorDefault("LegendFontSize"))
                ln->props.put(keel::String::from("FontSize", mr_), Value::scalar(0.9 * axFsPt, mr_));
            if (!hasExplicitAncestorDefault("LegendFontName"))
                ln->props.put(keel::String::from("FontName", mr_), axFn);
            if (!hasExplicitAncestorDefault("LegendFontWeight"))
                ln->props.put(keel::String::from("FontWeight", mr_), axFw);
            if (!hasExplicitAncestorDefault("LegendFontAngle"))
                ln->props.put(keel::String::from("FontAngle", mr_), axFa);
        }
        if (GraphicsNode *ax2 = findNode(axId))
            ax2->legendId = lgId;
    }
    if (!labels.empty()) {
        if (GraphicsNode *ln = findNode(lgId))
            ln->legendAutoString = false;
        Value c = Value::cell(1, labels.size(), mr_);
        for (keel::usize i = 0; i < labels.size(); ++i)
            c.cellAt(i) = Value::fromString(labels[i], mr_);
        setProperty(lgId, "String", keel::move(c), mr_);
        // Mirror legend labels onto the axes's chart children's DisplayName in creation order.
        if (const GraphicsNode *axCur = findNode(axId)) {
            keel::usize li = 0;
            for (keel::usize ci = 0; ci < axCur->children.size() && li < labels.size(); ++ci) {
                const NodeId cid = axCur->children[ci];
                const GraphicsNode *ch = findNode(cid);
                if (!ch || ch->classId == ClassId::Text || ch->classId == ClassId::Image)
                    continue;
                if (hasProperty(cid, "DisplayName")) {
                    setProperty(cid, "DisplayName", Value::fromString(labels[li], mr_), mr_);
                    ++li;
                }
            }
        }
    } else {
        if (GraphicsNode *ln = findNode(lgId))
            ln->legendAutoString = true;
        refreshAutoLegendString(axId, mr_);
    }
    adjustAxesPositionForDecorations(axId, mr_);
    return lgId;
}

NodeId GraphicsScene::createOrUpdateColorBar(NodeId axId)
{
    GraphicsNode *ax = findNode(axId);
    if (!ax || (ax->classId != ClassId::Axes && ax->classId != ClassId::PolarAxes))
        throw Error("colorbar: requires a valid Axes or PolarAxes.", 0, 0, "colorbar", "", "numkit:graphics:InvalidAxesHandle");

    const NodeId figId = containingFigure(axId);
    NodeId cbId = ax->colorBarId;
    if (findNode(cbId) == nullptr) {
        const keel::f64 axFsPt = fontSizeInPoints(axId, mr_);
        const Value axFn = getProperty(axId, "FontName", mr_);
        const Value axFw = getProperty(axId, "FontWeight", mr_);
        const Value axFa = getProperty(axId, "FontAngle", mr_);
        auto hasExplicitAncestorDefault = [&](keel::StringRef propKey) -> bool {
            NodeId cur = figId;
            while (cur != kInvalidNodeId) {
                const GraphicsNode *cn = findNode(cur);
                if (!cn) break;
                if (cn->defaults.get(propKey) != nullptr) return true;
                cur = cn->parentId;
            }
            return false;
        };
        cbId = allocateNode(ClassId::ColorBar, figId);
        const NodeId lblId = allocateNode(ClassId::Text, kInvalidNodeId);
        if (GraphicsNode *ln = findNode(lblId)) {
            ln->ownerAxesId = cbId;
            ln->parentId = cbId;
            ln->fontSizeManual = false;
            ln->fontWeightManual = false;
            ln->props.put(keel::String::from("Rotation", mr_), Value::scalar(90.0, mr_));
            if (!hasExplicitAncestorDefault("ColorBarFontSize"))
                ln->props.put(keel::String::from("FontSize", mr_),
                              Value::scalar(layout::kColorBarFontScale * axFsPt, mr_));
            if (!hasExplicitAncestorDefault("ColorBarFontName"))
                ln->props.put(keel::String::from("FontName", mr_), axFn);
            if (!hasExplicitAncestorDefault("ColorBarFontWeight"))
                ln->props.put(keel::String::from("FontWeight", mr_), axFw);
            if (!hasExplicitAncestorDefault("ColorBarFontAngle"))
                ln->props.put(keel::String::from("FontAngle", mr_), axFa);
        }
        if (GraphicsNode *cb = findNode(cbId)) {
            cb->ownerAxesId = axId;
            cb->xLabelId = lblId;
            cb->fontSizeManual = false;
            cb->fontWeightManual = false;
            if (!hasExplicitAncestorDefault("ColorBarFontSize"))
                cb->props.put(keel::String::from("FontSize", mr_),
                              Value::scalar(layout::kColorBarFontScale * axFsPt, mr_));
            if (!hasExplicitAncestorDefault("ColorBarFontName"))
                cb->props.put(keel::String::from("FontName", mr_), axFn);
            if (!hasExplicitAncestorDefault("ColorBarFontWeight"))
                cb->props.put(keel::String::from("FontWeight", mr_), axFw);
            if (!hasExplicitAncestorDefault("ColorBarFontAngle"))
                cb->props.put(keel::String::from("FontAngle", mr_), axFa);
        }
        if (GraphicsNode *ax2 = findNode(axId))
            ax2->colorBarId = cbId;
    }
    const Value clim = getProperty(axId, "CLim", mr_);
    if (clim.numel() == 2) {
        if (GraphicsNode *cb = findNode(cbId))
            cb->props.put(keel::String::from("Limits", mr_), clim);
    }
    adjustAxesPositionForDecorations(axId, mr_);
    return cbId;
}

NodeId GraphicsScene::createConstantLine(NodeId axId, char axisChar, keel::f64 value, keel::StringRef label)
{
    const NodeId targetAx = (axId != kInvalidNodeId) ? axId : ensureCurrentAxes();
    const NodeId clId = allocateNode(ClassId::ConstantLine, targetAx);
    if (GraphicsNode *cl = findNode(clId)) {
        const char axStr[2] = {(axisChar == 'y' || axisChar == 'Y') ? 'y' : 'x', '\0'};
        cl->props.put(keel::String::from("InterceptAxis", mr_), Value::fromString(axStr, mr_));
        cl->props.put(keel::String::from("Value", mr_), Value::scalar(value, mr_));
        if (!label.empty())
            cl->props.put(keel::String::from("Label", mr_), Value::fromString(label, mr_));
    }
    return clId;
}

void GraphicsScene::linkAxes(keel::ArrayRef<NodeId> axIds, keel::StringRef mode)
{
    const bool lx = asciiEqualNoCase(mode, "x") || asciiEqualNoCase(mode, "xy");
    const bool ly = asciiEqualNoCase(mode, "y") || asciiEqualNoCase(mode, "xy");
    const bool isOff = asciiEqualNoCase(mode, "off");
    if (!lx && !ly && !isOff) {
        throw Error("linkaxes: option must be 'x', 'y', 'xy', or 'off'.",
                    0, 0, "linkaxes", "", "numkit:graphics:InvalidOption");
    }

    // Remove these axes from any existing link groups.
    for (auto &grp : linkGroups_) {
        for (keel::usize i = grp.axes.size(); i > 0; --i) {
            const NodeId id = grp.axes[i - 1];
            bool match = false;
            for (NodeId q : axIds) {
                if (q == id) { match = true; break; }
            }
            if (match)
                grp.axes.erase(i - 1);
        }
    }

    if (isOff || axIds.size() < 2)
        return;

    AxisLinkGroup grp;
    for (NodeId id : axIds) {
        if (const GraphicsNode *n = findNode(id); n && n->classId == ClassId::Axes)
            grp.axes.push_back(id);
    }
    if (grp.axes.size() < 2)
        return;
    grp.linkX = lx;
    grp.linkY = ly;

    // Synchronize initial limits to the union across linked axes (MATLAB linkaxes behavior).
    auto syncUnion = [&](bool isX) {
        keel::f64 lo = keel::Limits<keel::f64>::infinity();
        keel::f64 hi = -keel::Limits<keel::f64>::infinity();
        const char *prop = isX ? "XLim" : "YLim";
        for (NodeId id : grp.axes) {
            const Value lv = getProperty(id, prop, mr_);
            if (lv.numel() >= 2) {
                lo = keel::min(lo, lv.elemAsDouble(0));
                hi = keel::max(hi, lv.elemAsDouble(1));
            }
        }
        if (keel::is_finite(lo) && keel::is_finite(hi) && hi > lo) {
            Value lim = Value::matrix(1, 2, ValueType::DOUBLE, mr_);
            lim.doubleDataMut()[0] = lo;
            lim.doubleDataMut()[1] = hi;
            inSyncGuard_ = true;
            for (NodeId id : grp.axes)
                setProperty(id, prop, lim, mr_);
            inSyncGuard_ = false;
        }
    };
    if (lx) syncUnion(true);
    if (ly) syncUnion(false);

    linkGroups_.push_back(keel::move(grp));
}

void GraphicsScene::computeAxesPlotBoxPt(NodeId axId, keel::f64 &plotWOut, keel::f64 &plotHOut,
                                         keel::Allocator *mr) const
{
    auto *res = mr ? mr : mr_;
    keel::f64 figW = 560.0, figH = 420.0;
    figureSizePx(*this, axId, figW, figH, res);
    keel::f64 posW = 0.775, posH = 0.815;
    const Value axPos = getProperty(axId, "Position", res);
    if (axPos.isNumeric() && axPos.numel() >= 4
        && axPos.elemAsDouble(2) > 0.0 && axPos.elemAsDouble(3) > 0.0) {
        posW = axPos.elemAsDouble(2);
        posH = axPos.elemAsDouble(3);
    }
    keel::f64 w = figW * posW;
    keel::f64 h = figH * posH;

    auto shrinkToAspect = [&](keel::f64 targetAspect) {
        if (!(targetAspect > 0.0) || !(w > 0.0) || !(h > 0.0))
            return;
        if (w / h > targetAspect)
            w = h * targetAspect;
        else
            h = w / targetAspect;
    };

    const GraphicsNode *ax = findNode(axId);
    if (ax && ax->classId == ClassId::Axes) {
        if (asciiEqualNoCase(getProperty(axId, "PlotBoxAspectRatioMode", res).toString(), "manual")) {
            const Value pbar = getProperty(axId, "PlotBoxAspectRatio", res);
            if (pbar.isNumeric() && pbar.numel() >= 2
                && pbar.elemAsDouble(0) > 0.0 && pbar.elemAsDouble(1) > 0.0) {
                shrinkToAspect(pbar.elemAsDouble(0) / pbar.elemAsDouble(1));
            }
        } else if (asciiEqualNoCase(getProperty(axId, "DataAspectRatioMode", res).toString(), "manual")) {
            const bool limAuto = asciiEqualNoCase(getProperty(axId, "XLimMode", res).toString(), "auto")
                && asciiEqualNoCase(getProperty(axId, "YLimMode", res).toString(), "auto")
                && !asciiEqualNoCase(getProperty(axId, "XLimitMethod", res).toString(), "tight")
                && !asciiEqualNoCase(getProperty(axId, "YLimitMethod", res).toString(), "tight");
            const bool imageOnly = ax->boundsHasImage && !ax->boundsHasNonImage;
            const bool expandLimits = limAuto && !imageOnly;
            if (!expandLimits) {
                const Value dar = getProperty(axId, "DataAspectRatio", res);
                const Value xl = getProperty(axId, "XLim", res);
                const Value yl = getProperty(axId, "YLim", res);
                if (dar.isNumeric() && dar.numel() >= 2 && xl.isNumeric() && xl.numel() >= 2
                    && yl.isNumeric() && yl.numel() >= 2) {
                    const keel::f64 darRatio = dar.elemAsDouble(0) / keel::max(dar.elemAsDouble(1), 1e-12);
                    const keel::f64 dx = xl.elemAsDouble(1) - xl.elemAsDouble(0);
                    const keel::f64 dy = yl.elemAsDouble(1) - yl.elemAsDouble(0);
                    if (darRatio > 0.0 && dx > 0.0 && dy > 0.0)
                        shrinkToAspect((dx / dy) / darRatio);
                }
            }
        }
    }
    plotWOut = w;
    plotHOut = h;
}

Value GraphicsScene::computeAxesTightInsetNormalized(NodeId axId, keel::Allocator *mr) const
{
    auto *res = mr ? mr : mr_;
    keel::f64 figW = 560.0, figH = 420.0;
    figureSizePx(*this, axId, figW, figH, res);
    keel::f64 plotW = 434.0, plotH = 342.0;
    computeAxesPlotBoxPt(axId, plotW, plotH, res);
    const layout::AxesDecorationMetrics m = measureAxesDecorations(*this, axId, plotW, plotH, res);
    return makeVec4Local(m.tightInsetPx.left / figW,
                         m.tightInsetPx.bottom / figH,
                         m.tightInsetPx.right / figW,
                         m.tightInsetPx.top / figH, res);
}

void GraphicsScene::recomputeAutoTicksForAxis(NodeId axId, char axisChar, keel::Allocator *mr)
{
    auto *res = mr ? mr : mr_;
    GraphicsNode *ax = findNode(axId);
    if (!ax || ax->classId != ClassId::Axes)
        return;

    const char *limProp = (axisChar == 'x') ? "XLim" : (axisChar == 'y' ? "YLim" : "ZLim");
    const char *sclProp = (axisChar == 'x') ? "XScale" : (axisChar == 'y' ? "YScale" : "ZScale");
    const char *tkProp  = (axisChar == 'x') ? "XTick" : (axisChar == 'y' ? "YTick" : "ZTick");
    const char *tkmProp = (axisChar == 'x') ? "XTickMode" : (axisChar == 'y' ? "YTickMode" : "ZTickMode");
    const char *tlProp  = (axisChar == 'x') ? "XTickLabel" : (axisChar == 'y' ? "YTickLabel" : "ZTickLabel");
    const char *tlmProp = (axisChar == 'x') ? "XTickLabelMode" : (axisChar == 'y' ? "YTickLabelMode" : "ZTickLabelMode");

    const Value tkm = getProperty(axId, tkmProp, res);
    if (!asciiEqualNoCase(tkm.toString(), "auto"))
        return;

    const Value lim = getProperty(axId, limProp, res);
    if (lim.numel() < 2)
        return;
    const Value scl = getProperty(axId, sclProp, res);
    const bool isLog = asciiEqualNoCase(scl.toString(), "log");

    keel::f64 plotW = 434.0, plotH = 342.0;
    computeAxesPlotBoxPt(axId, plotW, plotH, res);
    const Value viewV = getProperty(axId, "View", res);
    const bool isView3D = (viewV.isNumeric() && viewV.numel() >= 2
                           && keel::abs(viewV.elemAsDouble(1) - 90.0) > 1e-6);
    bool isHoriz = (axisChar == 'x');
    keel::f64 axisPt = isHoriz ? plotW : plotH;
    if (isView3D) {
        axisPt = numkit::figrender::projected3dAxisPt(
            plotW, plotH, viewV.elemAsDouble(0), viewV.elemAsDouble(1), axisChar);
        isHoriz = false;
    } else {
        const keel::f64 fsPt = fontSizeInPoints(axId, res);
        const keel::f64 rawFsScale = keel::max(0.6, fsPt / 10.0);
        const keel::f64 fsScale = isHoriz ? (1.0 + 0.95 * (rawFsScale - 1.0))
                                          : (1.0 + 0.35 * (rawFsScale - 1.0));
        const keel::String fn = getProperty(axId, "FontName", res).toString();
        const bool isMono = asciiEqualNoCase(fn, "courier") || asciiEqualNoCase(fn, "courier new")
                            || asciiEqualNoCase(fn, "fixedwidth") || asciiEqualNoCase(fn, "monospace");
        axisPt /= (fsScale * (isHoriz && isMono ? 1.18 : 1.0));
    }

    Value ticks, labels;
    buildNiceTicks(lim.elemAsDouble(0), lim.elemAsDouble(1), isLog, axisPt, isHoriz, ticks, labels, res);

    const bool routeRight = (axisChar == 'y' && ax->yyRightActive && ax->yAxisRightId != kInvalidNodeId);
    const Value tlm = getProperty(axId, tlmProp, res);
    const bool labelsAuto = asciiEqualNoCase(tlm.toString(), "auto");
    if (!routeRight) {
        ax->props.put(keel::String::from(tkProp, mr_), ticks);
        if (labelsAuto)
            ax->props.put(keel::String::from(tlProp, mr_), labels);
    }

    // Sync ticks to owned ruler
    const NodeId rid = (axisChar == 'x') ? ax->xAxisId
                     : (axisChar == 'y' ? (routeRight ? ax->yAxisRightId : ax->yAxisId)
                                        : ax->zAxisId);
    if (GraphicsNode *rn = findNode(rid)) {
        rn->props.put(keel::String::from("TickValues", mr_), ticks);
        if (labelsAuto)
            rn->props.put(keel::String::from("TickLabels", mr_), labels);
    }
}

void GraphicsScene::syncAxesToRuler(NodeId axId, char axisChar, keel::StringRef axProp,
                                    const Value &val, keel::Allocator *mr)
{
    if (inSyncGuard_) return;
    const GraphicsNode *ax = findNode(axId);
    if (!ax || ax->classId != ClassId::Axes)
        return;
    const NodeId rid = (axisChar == 'x') ? ax->xAxisId
                     : (axisChar == 'y' ? (ax->yyRightActive && ax->yAxisRightId != kInvalidNodeId ? ax->yAxisRightId : ax->yAxisId)
                                        : ax->zAxisId);
    GraphicsNode *rn = findNode(rid);
    if (!rn)
        return;

    const char *rProp = nullptr;
    const char *rMode = nullptr;
    if (axProp == "XLim" || axProp == "YLim" || axProp == "ZLim") { rProp = "Limits"; rMode = "LimitsMode"; }
    else if (axProp == "XLimMode" || axProp == "YLimMode" || axProp == "ZLimMode") { rProp = "LimitsMode"; }
    else if (axProp == "XScale" || axProp == "YScale" || axProp == "ZScale") { rProp = "Scale"; }
    else if (axProp == "XDir" || axProp == "YDir" || axProp == "ZDir") { rProp = "Direction"; }
    else if (axProp == "XColor" || axProp == "YColor" || axProp == "ZColor") { rProp = "Color"; rMode = "ColorMode"; }
    else if (axProp == "XTick" || axProp == "YTick" || axProp == "ZTick") { rProp = "TickValues"; rMode = "TickValuesMode"; }
    else if (axProp == "XTickMode" || axProp == "YTickMode" || axProp == "ZTickMode") { rProp = "TickValuesMode"; }
    else if (axProp == "XTickLabel" || axProp == "YTickLabel" || axProp == "ZTickLabel") { rProp = "TickLabels"; rMode = "TickLabelsMode"; }
    else if (axProp == "XTickLabelMode" || axProp == "YTickLabelMode" || axProp == "ZTickLabelMode") { rProp = "TickLabelsMode"; }
    else if (axProp == "XTickLabelRotation" || axProp == "YTickLabelRotation" || axProp == "ZTickLabelRotation") { rProp = "TickLabelRotation"; rMode = "TickLabelRotationMode"; }
    else if (axProp == "XMinorTick" || axProp == "YMinorTick" || axProp == "ZMinorTick") { rProp = "MinorTick"; }

    if (rProp) {
        rn->props.put(keel::String::from(rProp, mr_), val);
        if (rMode)
            rn->props.put(keel::String::from(rMode, mr_), Value::fromString("manual", mr ? mr : mr_));
        rn->version = generation_ + 1;
    }
}

void GraphicsScene::syncRulerToAxes(NodeId rulerId, keel::StringRef rulerProp,
                                    const Value &val, keel::Allocator *mr)
{
    if (inSyncGuard_) return;
    const GraphicsNode *rn = findNode(rulerId);
    if (!rn || rn->classId != ClassId::NumericRuler || rn->ownerAxesId == kInvalidNodeId)
        return;
    const NodeId axId = rn->ownerAxesId;
    GraphicsNode *ax = findNode(axId);
    if (!ax || ax->classId != ClassId::Axes)
        return;
    // Only push back to Axes scalar properties if this ruler is the active side.
    if (rn->rulerAxis == 'y' && ax->yyRightActive) return;
    if (rn->rulerAxis == 'Y' && !ax->yyRightActive) return;

    const char pfx = (rn->rulerAxis == 'x') ? 'X' : ((rn->rulerAxis == 'z') ? 'Z' : 'Y');
    keel::String axProp;
    keel::String axMode;
    if (rulerProp == "Limits")               { axProp.push_back(pfx); axProp.append("Lim"); axMode.push_back(pfx); axMode.append("LimMode"); }
    else if (rulerProp == "LimitsMode")      { axProp.push_back(pfx); axProp.append("LimMode"); }
    else if (rulerProp == "Scale")           { axProp.push_back(pfx); axProp.append("Scale"); }
    else if (rulerProp == "Direction")       { axProp.push_back(pfx); axProp.append("Dir"); }
    else if (rulerProp == "Color")           { axProp.push_back(pfx); axProp.append("Color"); axMode.push_back(pfx); axMode.append("ColorMode"); }
    else if (rulerProp == "TickValues")      { axProp.push_back(pfx); axProp.append("Tick"); axMode.push_back(pfx); axMode.append("TickMode"); }
    else if (rulerProp == "TickValuesMode")  { axProp.push_back(pfx); axProp.append("TickMode"); }
    else if (rulerProp == "TickLabels")      { axProp.push_back(pfx); axProp.append("TickLabel"); axMode.push_back(pfx); axMode.append("TickLabelMode"); }
    else if (rulerProp == "TickLabelsMode")  { axProp.push_back(pfx); axProp.append("TickLabelMode"); }
    else if (rulerProp == "TickLabelRotation") { axProp.push_back(pfx); axProp.append("TickLabelRotation"); axMode.push_back(pfx); axMode.append("TickLabelRotationMode"); }
    else if (rulerProp == "MinorTick")       { axProp.push_back(pfx); axProp.append("MinorTick"); }
    else return;

    ax->props.put(keel::String::from(axProp, mr_), val);
    if (!axMode.empty())
        ax->props.put(keel::String::from(axMode, mr_), Value::fromString("manual", mr ? mr : mr_));
    ax->version = generation_ + 1;

    if (rulerProp == "Limits" || rulerProp == "Scale")
        recomputeAutoTicksForAxis(axId, (pfx == 'X') ? 'x' : (pfx == 'Z' ? 'z' : 'y'), mr);
    if (rulerProp == "Limits" && (pfx == 'X' || pfx == 'Y'))
        propagateLinkedLimits(axId, pfx == 'X', val, mr);
}

void GraphicsScene::propagateLinkedLimits(NodeId srcAxId, bool isX, const Value &limVal, keel::Allocator *mr)
{
    if (inSyncGuard_) return;
    const char *prop = isX ? "XLim" : "YLim";
    inSyncGuard_ = true;
    for (const auto &grp : linkGroups_) {
        if ((isX && !grp.linkX) || (!isX && !grp.linkY))
            continue;
        bool inGroup = false;
        for (NodeId id : grp.axes) {
            if (id == srcAxId) { inGroup = true; break; }
        }
        if (!inGroup) continue;
        for (NodeId id : grp.axes) {
            if (id == srcAxId || findNode(id) == nullptr) continue;
            if (GraphicsNode *peer = findNode(id)) {
                peer->props.put(keel::String::from(prop, mr_), limVal);
                peer->props.put(keel::String::from(isX ? "XLimMode" : "YLimMode", mr_),
                                Value::fromString("manual", mr ? mr : mr_));
                peer->version = generation_ + 1;
                recomputeAutoTicksForAxis(id, isX ? 'x' : 'y', mr);
                emitEvent(SceneEventKind::PropertyChanged, id, kInvalidNodeId, prop);
            }
        }
    }
    inSyncGuard_ = false;
}

} // namespace numkit::gfx
