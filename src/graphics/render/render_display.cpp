// src/graphics/render/render_display.cpp
//
// Display-list primitives, tick formatting, clipping, grid/chrome, colorbar,
// legend, annotations, and top-level layout coordinator.

#include "render/render_internal.hpp"

#include <keel/algo.h>
#include <keel/math.h>
#include <keel/number.h>
#include <keel/utf8.h>

namespace numkit::figrender {

// ── Public tick helpers ──────────────────────────────────────────────
keel::Array<keel::f64> niceTicks(keel::f64 mn, keel::f64 mx, keel::i32 target)
{
    keel::Array<keel::f64> major;
    const keel::f64 range = mx - mn;
    if (!(range > 0.0)) {
        major.push_back(mn);
        return major;
    }
    const keel::f64 rough = range / keel::as<keel::f64>(target);
    const keel::f64 pow10 = keel::pow(10.0, keel::floor(keel::log10(rough)));
    const keel::f64 norm = rough / pow10;
    const keel::f64 step = norm <= 1.0 ? pow10
                         : norm <= 2.0 ? 2.0 * pow10
                         : norm <= 5.0 ? 5.0 * pow10 : 10.0 * pow10;
    for (keel::f64 v = keel::ceil(mn / step - 1e-9) * step; v <= mx + step * 1e-9; v += step) {
        const keel::f64 snapped = (keel::abs(v) < step * 1e-10) ? 0.0 : v;
        char buf[64];
        keel::StringRef s = keel::format_f64_fixed_to(snapped, 6, buf);
        if (s.size() > 12)
            s = s.substr(0, 12);
        auto parsed = keel::parse_f64(s);
        major.push_back(parsed.is_ok() ? parsed.value() : snapped);
    }
    return major;
}

namespace {

keel::f64 ceilNice125(keel::f64 raw) noexcept
{
    if (!(raw > 0.0) || !keel::is_finite(raw))
        return 1.0;
    const keel::f64 p10 = keel::pow(10.0, keel::floor(keel::log10(raw)));
    const keel::f64 norm = raw / p10;
    const keel::f64 mult = (norm <= 1.0 + 1e-9) ? 1.0
                         : (norm <= 2.0 + 1e-9) ? 2.0
                         : (norm <= 5.0 + 1e-9) ? 5.0
                                                : 10.0;
    return mult * p10;
}

keel::f64 nextNice125(keel::f64 step) noexcept
{
    if (!(step > 0.0) || !keel::is_finite(step))
        return 1.0;
    const keel::f64 p10 = keel::pow(10.0, keel::floor(keel::log10(step) + 1e-12));
    const keel::f64 norm = step / p10;
    if (norm < 1.5) return 2.0 * p10;
    if (norm < 3.5) return 5.0 * p10;
    return 10.0 * p10;
}

keel::Array<keel::f64> generateTicksForStep(keel::f64 mn, keel::f64 mx, keel::f64 step)
{
    keel::Array<keel::f64> major;
    if (!(mx > mn) || !(step > 0.0) || !keel::is_finite(step)) {
        major.push_back(mn);
        return major;
    }
    const keel::f64 start = keel::ceil(mn / step - 1e-9) * step;
    for (keel::f64 v = start; v <= mx + step * 1e-9 && major.size() < 64; v += step) {
        const keel::f64 snapped = (keel::abs(v) < step * 1e-10) ? 0.0 : v;
        char buf[64];
        keel::StringRef s = keel::format_f64_fixed_to(snapped, 6, buf);
        if (s.size() > 12)
            s = s.substr(0, 12);
        auto parsed = keel::parse_f64(s);
        major.push_back(parsed.is_ok() ? parsed.value() : snapped);
    }
    return major;
}

} // anonymous namespace

keel::f64 niceTickStepForAxis(keel::f64 mn, keel::f64 mx, keel::f64 axisPt, bool isHorizontal) noexcept
{
    const keel::f64 span = mx - mn;
    if (!(span > 0.0) || !keel::is_finite(span))
        return 0.2;
    const keel::f64 lenPt = (axisPt > 0.0 && keel::is_finite(axisPt))
                                ? axisPt
                                : (isHorizontal ? 434.0 : 342.0);
    const keel::f64 minPx = isHorizontal ? 42.0 : 24.0;
    const keel::f64 maxIntervals = keel::clamp(lenPt / minPx, 2.0, 10.0);
    keel::f64 step = ceilNice125(span / maxIntervals);

    if (isHorizontal) {
        // Avoid cramped horizontal labels (e.g. "-0.5" on a narrow square box)
        // when the next coarser nice step still covers the axis cleanly.
        const auto ticks = generateTicksForStep(mn, mx, step);
        keel::usize maxChars = 1;
        for (keel::f64 tv : ticks) {
            const keel::String lbl = tickLabel(tv);
            if (lbl.size() > maxChars)
                maxChars = lbl.size();
        }
        const keel::f64 pxPerStep = lenPt * (step / span);
        const keel::f64 minLabelPitch = keel::max(42.0, keel::as<keel::f64>(maxChars) * 6.5 + 22.0);
        if (pxPerStep < minLabelPitch) {
            const keel::f64 coarser = nextNice125(step);
            const auto cticks = generateTicksForStep(mn, mx, coarser);
            if (cticks.size() >= 3 && (cticks.back() - cticks.front()) >= 0.85 * span)
                step = coarser;
        }
    }
    return step;
}

keel::Array<keel::f64> niceTicksForAxis(keel::f64 mn, keel::f64 mx, keel::f64 axisPt, bool isHorizontal)
{
    if (!(mx > mn) || !keel::is_finite(mn) || !keel::is_finite(mx)) {
        keel::Array<keel::f64> out;
        if (keel::is_finite(mn))
            out.push_back(mn);
        return out;
    }
    const keel::f64 step = niceTickStepForAxis(mn, mx, axisPt, isHorizontal);
    return generateTicksForStep(mn, mx, step);
}

keel::f64 projected3dAxisPt(keel::f64 plotWPt, keel::f64 plotHPt,
                            keel::f64 azDeg, keel::f64 elDeg, char axisChar) noexcept
{
    const keel::f64 w = (plotWPt > 0.0 && keel::is_finite(plotWPt)) ? plotWPt : 434.0;
    const keel::f64 h = (plotHPt > 0.0 && keel::is_finite(plotHPt)) ? plotHPt : 342.0;
    const keel::f64 az = azDeg * (keel::kPi / 180.0);
    const keel::f64 el = elDeg * (keel::kPi / 180.0);
    const keel::f64 cAz = keel::abs(keel::cos(az));
    const keel::f64 sAz = keel::abs(keel::sin(az));
    const keel::f64 cEl = keel::abs(keel::cos(el));
    const keel::f64 sEl = keel::abs(keel::sin(el));
    const keel::f64 spanX = keel::max(1e-6, cAz + sAz);
    const keel::f64 spanY = keel::max(1e-6, (cAz + sAz) * sEl + cEl);
    const keel::f64 scX = w / spanX;
    const keel::f64 scY = h / spanY;
    if (axisChar == 'z' || axisChar == 'Z')
        return keel::max(56.0, cEl * scY);
    const keel::f64 dx = ((axisChar == 'x' || axisChar == 'X') ? cAz : sAz) * scX;
    const keel::f64 dy = ((axisChar == 'x' || axisChar == 'X') ? sAz : cAz) * sEl * scY;
    const keel::f64 maxIntervals = keel::clamp(keel::max(dx / 52.0, dy / 22.0), 2.0, 8.0);
    return maxIntervals * 24.0;
}

keel::Array<keel::f64> logTicks(keel::f64 mn, keel::f64 mx)
{
    keel::Array<keel::f64> major;
    if (!(mn > 0.0) || !(mx > mn))
        return major;
    const keel::i32 lmin = keel::as<keel::i32>(keel::floor(keel::log10(mn)));
    const keel::i32 lmax = keel::as<keel::i32>(keel::ceil(keel::log10(mx)));
    for (keel::i32 p = lmin; p <= lmax; ++p) {
        const keel::f64 base = keel::pow(10.0, keel::as<keel::f64>(p));
        if (base >= mn && base <= mx)
            major.push_back(base);
    }
    return major;
}

keel::String tickLabel(keel::f64 v)
{
    if (v == 0.0)
        return keel::String::from("0");
    char buf[32];
    keel::String s = keel::String::from(keel::format_f64_general_to(v, 6, buf));
    const keel::usize e = s.find('e');
    if (e != keel::kInvalidIndex) {
        const keel::StringRef mantRef = s.substr(0, e);
        const keel::StringRef expRef = s.substr(e + 1);
        const bool neg = !expRef.empty() && expRef[0] == '-';
        keel::usize k = 0;
        while (k < expRef.size() && (expRef[k] == '+' || expRef[k] == '-'))
            ++k;
        while (k + 1 < expRef.size() && expRef[k] == '0')
            ++k;
        keel::usize mlen = mantRef.size();
        if (mlen > 1 && mantRef[mlen - 1] == '0' && mantRef.find('.') != keel::kInvalidIndex) {
            while (mlen > 0 && mantRef[mlen - 1] == '0')
                --mlen;
        }
        if (mlen > 0 && mantRef[mlen - 1] == '.')
            --mlen;
        keel::String out;
        out.append(mantRef.substr(0, mlen));
        out.push_back('e');
        if (neg)
            out.push_back('-');
        out.append(expRef.substr(k));
        return out;
    }
    if (s.find('.') != keel::kInvalidIndex) {
        while (!s.empty() && s.back() == '0')
            s.pop_back();
        if (!s.empty() && s.back() == '.')
            s.pop_back();
    }
    return s;
}

namespace detail {

namespace {

keel::String formatTickSpec(keel::StringRef fmt, keel::f64 v)
{
    keel::String out;
    for (keel::usize i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%') {
            out.push_back(fmt[i]);
            continue;
        }
        if (i + 1 < fmt.size() && fmt[i + 1] == '%') {
            out.push_back('%');
            ++i;
            continue;
        }
        ++i;
        while (i < fmt.size() && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' '
                                  || fmt[i] == '#' || fmt[i] == '0'))
            ++i;
        while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9')
            ++i;
        keel::i32 prec = -1;
        if (i < fmt.size() && fmt[i] == '.') {
            ++i;
            prec = 0;
            while (i < fmt.size() && fmt[i] >= '0' && fmt[i] <= '9') {
                prec = prec * 10 + (fmt[i] - '0');
                ++i;
            }
        }
        if (i >= fmt.size()) break;
        const char sp = fmt[i];
        char b[64];
        if (sp == 'f' || sp == 'F')
            out.append(keel::format_f64_fixed_to(v, prec >= 0 ? prec : 6, b));
        else if (sp == 'e' || sp == 'E')
            out.append(keel::format_f64_scientific_to(v, prec >= 0 ? prec : 6, sp == 'E', b));
        else if (sp == 'g' || sp == 'G')
            out.append(keel::format_f64_general_to(v, prec >= 0 ? prec : 6, sp == 'G', b));
        else if (sp == 'd' || sp == 'i' || sp == 'u')
            out.append(keel::format_i64_to(keel::as<keel::i64>(keel::round(v)), b));
        else
            out.append(keel::format_f64_general_to(v, 6, b));
    }
    return out;
}

void dataRange(keel::ArrayRef<keel::f64> v, keel::f64 &lo, keel::f64 &hi) noexcept
{
    lo = +keel::kInf;
    hi = -keel::kInf;
    for (keel::f64 x : v) {
        if (keel::is_finite(x)) {
            lo = keel::min(lo, x);
            hi = keel::max(hi, x);
        }
    }
}

bool clipSegmentToRect(keel::f64 &x0, keel::f64 &y0, keel::f64 &x1, keel::f64 &y1,
                       const Rect &r) noexcept
{
    if (!keel::is_finite(x0) || !keel::is_finite(y0)
        || !keel::is_finite(x1) || !keel::is_finite(y1))
        return false;
    const keel::f64 dx = x1 - x0;
    const keel::f64 dy = y1 - y0;
    keel::f64 t0 = 0.0, t1 = 1.0;
    auto clipTest = [&](keel::f64 p, keel::f64 q) -> bool {
        if (keel::abs(p) < 1e-12)
            return q >= 0.0;
        const keel::f64 u = q / p;
        if (p < 0.0) {
            if (u > t1) return false;
            if (u > t0) t0 = u;
        } else {
            if (u < t0) return false;
            if (u < t1) t1 = u;
        }
        return true;
    };
    if (!clipTest(-dx, x0 - r.x0)) return false;
    if (!clipTest( dx, r.x1 - x0)) return false;
    if (!clipTest(-dy, y0 - r.y0)) return false;
    if (!clipTest( dy, r.y1 - y0)) return false;
    const keel::f64 nx0 = x0 + t0 * dx, ny0 = y0 + t0 * dy;
    const keel::f64 nx1 = x0 + t1 * dx, ny1 = y0 + t1 * dy;
    x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
    return true;
}

void imageEdges(keel::ArrayRef<keel::f64> v, keel::usize cells,
                keel::f64 &e0, keel::f64 &e1, keel::f64 &pad) noexcept
{
    if (v.size() < 2 || cells == 0) {
        e0 = 0.5;
        e1 = cells > 0 ? keel::as<keel::f64>(cells) + 0.5 : 1.5;
        pad = 0.5;
        return;
    }
    const keel::f64 span = v.back() - v.front();
    if (v.size() == cells + 1) {
        e0 = v.front();
        e1 = v.back();
    } else {
        const keel::f64 sp = cells > 1 ? span / keel::as<keel::f64>(cells - 1)
                                       : (span > 0.0 ? span : 1.0);
        e0 = v.front() - sp * 0.5;
        e1 = v.back() + sp * 0.5;
    }
    pad = cells > 1 ? span / (2.0 * keel::as<keel::f64>(cells - 1))
                    : (span > 0.0 ? span * 0.5 : 0.5);
}

keel::Array<keel::f64> minorTickPositions(const AxisRange &ar, keel::ArrayRef<keel::f64> major)
{
    keel::Array<keel::f64> minor;
    if (ar.log) {
        const keel::i32 p0 = keel::as<keel::i32>(keel::floor(keel::log10(ar.lo)));
        const keel::i32 p1 = keel::as<keel::i32>(keel::ceil(keel::log10(ar.hi)));
        for (keel::i32 p = p0; p <= p1; ++p) {
            const keel::f64 base = keel::pow(10.0, keel::as<keel::f64>(p));
            for (keel::i32 m = 2; m <= 9; ++m) {
                const keel::f64 v = base * keel::as<keel::f64>(m);
                if (v > ar.lo && v < ar.hi)
                    minor.push_back(v);
            }
        }
        return minor;
    }
    if (major.size() < 2)
        return minor;
    const keel::f64 step = major[1] - major[0];
    if (!(step > 0.0))
        return minor;
    const keel::f64 sub = step * 0.25;
    const keel::f64 start = keel::ceil(ar.lo / sub) * sub;
    for (keel::f64 v = start; v < ar.hi - sub * 1e-4; v += sub) {
        if (v > ar.lo + sub * 1e-4)
            minor.push_back(v);
    }
    return minor;
}

void renderColorbar(const RenderAxes &ax, const Rect &plot, keel::StringRef cbSide,
                    keel::f64 rightXTickOverhangPx,
                    keel::f64 uiScale, keel::f64 ptToPx, keel::Array<Cmd> &out)
{
    if (cbSide.empty() || cbSide == "none")
        return;

    keel::f64 lo = 0.0, hi = 1.0;
    if (ax.hasCLim) {
        lo = ax.cLo;
        hi = ax.cHi;
    } else {
        bool foundC = false;
        keel::f64 fLo = +keel::kInf, fHi = -keel::kInf;
        for (const auto &ds : ax.datasets) {
            if (!ds.visible) continue;
            if (ds.kind == RenderChartKind::ImageIndexed && !ds.imagePixels.empty()) {
                fLo = keel::min(fLo, ds.cmin);
                fHi = keel::max(fHi, ds.cmax);
                foundC = true;
            } else if ((ds.kind == RenderChartKind::Contour || ds.kind == RenderChartKind::Surface
                        || ds.kind == RenderChartKind::Mesh) && !ds.z.empty()) {
                keel::f64 a = 0.0, b = 0.0;
                dataRange(ds.z.as_ref(), a, b);
                if (keel::is_finite(a) && keel::is_finite(b)) {
                    fLo = keel::min(fLo, a);
                    fHi = keel::max(fHi, b);
                    foundC = true;
                }
            } else if (ds.kind == RenderChartKind::Scatter && ds.cdataCols == 1 && !ds.cdata.empty()) {
                keel::f64 a = 0.0, b = 0.0;
                dataRange(ds.cdata.as_ref(), a, b);
                if (keel::is_finite(a) && keel::is_finite(b)) {
                    fLo = keel::min(fLo, a);
                    fHi = keel::max(fHi, b);
                    foundC = true;
                }
            }
        }
        if (foundC && fHi > fLo) {
            lo = fLo;
            hi = fHi;
        }
    }

    const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
    const keel::f64 cbPt = (ax.colorbarFont.hasCustom && ax.colorbarFont.sizePt > 0.0)
                               ? ax.colorbarFont.sizePt : (baseFS * gfx::layout::kColorBarFontScale);
    const keel::f64 cbFS = cbPt * ptToPx;
    const keel::StringRef cbFam = (ax.colorbarFont.hasCustom && !ax.colorbarFont.family.empty())
                                      ? ax.colorbarFont.family.as_ref() : ax.fontName.as_ref();
    const bool cbBold = ax.colorbarFont.hasCustom ? ax.colorbarFont.bold : ax.fontBold;
    const bool cbItalic = ax.colorbarFont.hasCustom ? ax.colorbarFont.italic : ax.fontItalic;
    const keel::f64 thick = gfx::layout::kColorBarThickPx * uiScale;
    const bool vert = (cbSide == "east" || cbSide == "west");
    const keel::f64 eastExtra = (cbSide == "east") ? keel::max(0.0, rightXTickOverhangPx) : 0.0;
    const keel::f64 gap = vert
                              ? (gfx::layout::kColorBarGapPx * uiScale + eastExtra)
                              : (cbSide == "north"
                                     ? ((ax.title.empty() ? gfx::layout::kColorBarGapPx : 26.0) * uiScale)
                                     : ((ax.xlabel.empty() ? 22.0 : 38.0) * uiScale));
    const keel::f64 sx = vert ? (cbSide == "west" ? plot.x0 - gap - thick : plot.x1 + gap) : plot.x0;
    const keel::f64 sy = vert ? plot.y0 : (cbSide == "north" ? plot.y0 - gap - thick : plot.y1 + gap);
    const keel::f64 sw = vert ? thick : (plot.x1 - plot.x0);
    const keel::f64 sh = vert ? (plot.y1 - plot.y0) : thick;

    const keel::i32 pw = keel::max(1, keel::as<keel::i32>(keel::round_i64(sw)));
    const keel::i32 ph = keel::max(1, keel::as<keel::i32>(keel::round_i64(sh)));
    keel::Array<keel::u8> grad;
    grad.resize(keel::as<keel::usize>(pw) * keel::as<keel::usize>(ph) * 4u, 255u);
    for (keel::i32 py = 0; py < ph; ++py) {
        for (keel::i32 px = 0; px < pw; ++px) {
            const keel::f64 t = vert ? (1.0 - (keel::as<keel::f64>(py) + 0.5) / keel::as<keel::f64>(ph))
                                     : ((keel::as<keel::f64>(px) + 0.5) / keel::as<keel::f64>(pw));
            const RenderRgb c = sampleColormap(t, ax.colormapName.as_ref(), ax.customColormap.as_ref());
            const keel::usize o = (keel::as<keel::usize>(py) * keel::as<keel::usize>(pw)
                                   + keel::as<keel::usize>(px)) * 4u;
            grad[o] = c.r; grad[o + 1u] = c.g; grad[o + 2u] = c.b;
        }
    }

    Cmd strip;
    strip.kind = Cmd::Kind::Image;
    strip.rgbDirect = true;
    strip.imgW = pw;
    strip.imgH = ph;
    strip.img = keel::move(grad);
    strip.xs.push_back(sx); strip.xs.push_back(sx + keel::as<keel::f64>(pw));
    strip.ys.push_back(sy); strip.ys.push_back(sy + keel::as<keel::f64>(ph));
    out.push_back(keel::move(strip));

    const keel::f64 frameW = keel::max(0.75, 0.75 * uiScale);
    addLine(out, {sx, sx + sw, sx + sw, sx, sx}, {sy, sy, sy + sh, sy + sh, sy}, kAxisCol, frameW);

    const keel::f64 span = (hi > lo) ? (hi - lo) : 1.0;
    const keel::f64 cbFsScale = keel::max(0.6, cbPt / 10.0);
    const keel::f64 cbAxisPt = (vert ? sh : sw) / (keel::max(uiScale, 1e-6) * cbFsScale);
    const keel::Array<keel::f64> ticks = !ax.colorbarTicks.empty()
                                             ? ax.colorbarTicks.clone()
                                             : niceTicksForAxis(lo, hi, cbAxisPt, !vert);

    const keel::StringRef tdir = ax.colorbarTickDirection.empty()
                                     ? keel::StringRef("in")
                                     : ax.colorbarTickDirection.as_ref();
    const bool drawTickIn = (tdir == "in" || tdir == "both");
    const bool drawTickOut = (tdir == "out" || tdir == "both");
    const keel::f64 tlen = gfx::layout::kColorBarTickLenPx * uiScale;
    const keel::f64 tickTextGap = (gfx::layout::kColorBarTickTextGapPx
                                   + gfx::layout::colorBarOutwardTickExtraPx(tdir)) * uiScale;

    keel::f64 maxCbTickW = 0.0;
    for (keel::usize k = 0; k < ticks.size(); ++k) {
        const keel::f64 v = ticks[k];
        const keel::f64 t = (v - lo) / span;
        if (t < -1e-9 || t > 1.0 + 1e-9) continue;
        const keel::String lab = (k < ax.colorbarTickLabels.size())
                                     ? ax.colorbarTickLabels[k].clone()
                                     : tickLabel(v);
        if (vert) {
            const keel::f64 pyv = sy + sh - t * sh;
            const bool west = (cbSide == "west");
            if (drawTickIn || drawTickOut) {
                const keel::f64 edge = west ? sx : (sx + sw);
                const keel::f64 xIn = west ? (edge + tlen) : (edge - tlen);
                const keel::f64 xOut = west ? (edge - tlen) : (edge + tlen);
                const keel::f64 xA = drawTickIn ? xIn : edge;
                const keel::f64 xB = drawTickOut ? xOut : edge;
                addLine(out, {xA, xB}, {pyv, pyv}, kAxisCol, frameW);
            }
            const keel::f64 tw = addAlignedText(out, lab, west ? sx - tickTextGap : sx + sw + tickTextGap, pyv,
                                                cbFS, kTextCol, west ? RenderHAlign::Right : RenderHAlign::Left,
                                                TextVAlign::Middle, false, cbBold, cbFam, cbItalic);
            if (tw > maxCbTickW)
                maxCbTickW = tw;
        } else {
            const keel::f64 pxv = sx + t * sw;
            const bool north = (cbSide == "north");
            if (drawTickIn || drawTickOut) {
                const keel::f64 edge = north ? sy : (sy + sh);
                const keel::f64 yIn = north ? (edge + tlen) : (edge - tlen);
                const keel::f64 yOut = north ? (edge - tlen) : (edge + tlen);
                const keel::f64 yA = drawTickIn ? yIn : edge;
                const keel::f64 yB = drawTickOut ? yOut : edge;
                addLine(out, {pxv, pxv}, {yA, yB}, kAxisCol, frameW);
            }
            addAlignedText(out, lab, pxv, north ? sy - tickTextGap : sy + sh + tickTextGap,
                           cbFS, kTextCol, RenderHAlign::Center,
                           north ? TextVAlign::Baseline : TextVAlign::Top, false, cbBold, cbFam, cbItalic);
        }
    }

    if (!ax.colorbarLabel.empty()) {
        const keel::f64 cbLblPt = (ax.colorbarLabelFont.hasCustom && ax.colorbarLabelFont.sizePt > 0.0)
                                      ? ax.colorbarLabelFont.sizePt : cbPt;
        const keel::f64 cbLblFS = cbLblPt * ptToPx;
        const keel::StringRef cbLblFam = (ax.colorbarLabelFont.hasCustom && !ax.colorbarLabelFont.family.empty())
                                             ? ax.colorbarLabelFont.family.as_ref() : cbFam;
        const bool cbLblBold = ax.colorbarLabelFont.hasCustom ? ax.colorbarLabelFont.bold : cbBold;
        const bool cbLblItalic = ax.colorbarLabelFont.hasCustom ? ax.colorbarLabelFont.italic : cbItalic;
        const keel::f64 cbLblCapH = fontCapHeightPx(cbLblFS, cbLblBold, cbLblItalic, cbLblFam);
        const keel::f64 cbTickCapH = fontCapHeightPx(cbFS, cbBold, cbItalic, cbFam);
        const keel::f64 lblGap = gfx::layout::kColorBarLabelGapPx * uiScale;
        if (vert) {
            const bool west = (cbSide == "west");
            const keel::f64 lx = west
                                     ? (sx - tickTextGap - maxCbTickW - lblGap)
                                     : (sx + sw + tickTextGap + maxCbTickW + lblGap + cbLblCapH);
            addAlignedText(out, ax.colorbarLabel, lx, sy + sh * 0.5, cbLblFS, kTextCol,
                           RenderHAlign::Center, TextVAlign::Baseline, true,
                           cbLblBold, cbLblFam, cbLblItalic);
        } else {
            const bool north = (cbSide == "north");
            const keel::f64 ly = north
                                     ? (sy - tickTextGap - cbTickCapH - lblGap)
                                     : (sy + sh + tickTextGap + cbTickCapH + lblGap);
            addAlignedText(out, ax.colorbarLabel, sx + sw * 0.5, ly, cbLblFS, kTextCol,
                           RenderHAlign::Center, north ? TextVAlign::Baseline : TextVAlign::Top, false,
                           cbLblBold, cbLblFam, cbLblItalic);
        }
    }
}

void renderAxesGrid(const RenderAxes &ax, const PlotTransform &tf,
                    keel::ArrayRef<keel::f64> tx, keel::ArrayRef<keel::f64> ty,
                    keel::f64 uiScale, keel::Array<Cmd> &out)
{
    if (!ax.axisVisible)
        return;
    const keel::f64 xEps = (tf.xr.hi - tf.xr.lo) * 1e-6;
    const keel::f64 yEps = (tf.yr.hi - tf.yr.lo) * 1e-6;
    auto snapPx = [](keel::f64 p) noexcept { return keel::floor(p) + 0.5; };
    const bool drawMinorX = ax.gridMinor || (ax.gridMajor && tf.xr.log);
    const bool drawMinorY = ax.gridMinor || (ax.gridMajor && tf.yr.log);
    if (drawMinorX || drawMinorY) {
        const keel::f64 minorW = keel::max(1.0, 0.85 * uiScale);
        if (drawMinorX) {
            for (keel::f64 v : minorTickPositions(tf.xr, tx)) {
                const keel::f64 px = snapPx(tf.X(v));
                addLine(out, {px, px}, {tf.plot.y0, tf.plot.y1}, kMinorGridCol, minorW, RenderLineStyle::Dotted);
            }
        }
        if (drawMinorY) {
            for (keel::f64 v : minorTickPositions(tf.yr, ty)) {
                const keel::f64 py = snapPx(tf.Y(v));
                addLine(out, {tf.plot.x0, tf.plot.x1}, {py, py}, kMinorGridCol, minorW, RenderLineStyle::Dotted);
            }
        }
    }
    if (ax.gridMajor) {
        const keel::f64 gridW = keel::max(1.0, 0.85 * uiScale);
        for (keel::f64 v : tx) {
            if (v >= tf.xr.lo - xEps && v <= tf.xr.hi + xEps) {
                const keel::f64 px = snapPx(tf.X(v));
                addLine(out, {px, px}, {tf.plot.y0, tf.plot.y1}, kGridCol, gridW);
            }
        }
        for (keel::f64 v : ty) {
            if (v >= tf.yr.lo - yEps && v <= tf.yr.hi + yEps) {
                const keel::f64 py = snapPx(tf.Y(v));
                addLine(out, {tf.plot.x0, tf.plot.x1}, {py, py}, kGridCol, gridW);
            }
        }
    }
}

void renderAxesChrome(const RenderAxes &ax, const PlotTransform &tf,
                      keel::ArrayRef<keel::f64> tx, keel::ArrayRef<keel::f64> ty,
                      bool has3d, keel::f64 uiScale, keel::f64 ptToPx,
                      keel::Array<Cmd> &out)
{
    const keel::f64 boxW = keel::max(0.75, ax.lineWidth * uiScale);
    const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
    const keel::f64 tickFS = baseFS * ptToPx;
    const keel::f64 lMult = ax.labelFontSizeMultiplier > 0.0 ? ax.labelFontSizeMultiplier : 1.1;
    const keel::f64 tickCapH = fontCapHeightPx(tickFS, ax.fontBold, ax.fontItalic, ax.fontName);
    const keel::f64 tickLen = 5.0 * uiScale;
    const keel::f64 tickGap = gfx::layout::kAxisTickGapPx * uiScale;
    const keel::f64 xEps = (tf.xr.hi - tf.xr.lo) * 1e-6;
    const keel::f64 yEps = (tf.yr.hi - tf.yr.lo) * 1e-6;

    const RenderRgb leftYCol = (ax.yyEnabled && ax.hasYLeftColor) ? ax.yLeftColor : kAxisCol;
    const RenderRgb leftYTextCol = (ax.yyEnabled && ax.hasYLeftColor) ? ax.yLeftColor : kTextCol;
    const RenderRgb rightYCol = (ax.yyEnabled && ax.hasYRightColor) ? ax.yRightColor : kAxisCol;
    const RenderRgb rightYTextCol = (ax.yyEnabled && ax.hasYRightColor) ? ax.yRightColor : kTextCol;

    auto resolveLabelFont = [&](const RenderFontStyle &fs, keel::f64 &fsPxOut,
                                bool &boldOut, bool &italicOut, keel::StringRef &famOut) {
        const keel::f64 pt = (fs.hasCustom && fs.sizePt > 0.0) ? fs.sizePt : (baseFS * lMult);
        fsPxOut = pt * ptToPx;
        boldOut = fs.hasCustom ? fs.bold : ax.fontBold;
        italicOut = fs.hasCustom ? fs.italic : ax.fontItalic;
        famOut = (fs.hasCustom && !fs.family.empty()) ? fs.family.as_ref() : ax.fontName.as_ref();
    };

    auto drawLogOrPlainTick = [&](keel::f64 v, bool isLogAxis, keel::StringRef explicitLab,
                                  keel::f64 x, keel::f64 y, RenderRgb col,
                                  RenderHAlign halign, TextVAlign valign) -> keel::f64 {
        if (isLogAxis && explicitLab.empty() && v > 0.0) {
            const keel::f64 lp = keel::log10(v);
            const keel::i32 p = keel::as<keel::i32>(keel::round_i64(lp));
            if (keel::abs(lp - keel::as<keel::f64>(p)) < 1e-4) {
                char ebuf[32];
                const keel::StringRef expStr = keel::format_i64_to(p, ebuf);
                const keel::f64 expFS = tickFS * 0.72;
                const keel::f64 wBase = measureTextWidthPx("10", tickFS, ax.fontBold, ax.fontItalic, ax.fontName);
                const keel::f64 wExp = measureTextWidthPx(expStr, expFS, ax.fontBold, ax.fontItalic, ax.fontName);
                const keel::f64 totalW = wBase + wExp;
                keel::f64 bx = x;
                if (halign == RenderHAlign::Center) bx = x - totalW * 0.5;
                else if (halign == RenderHAlign::Right) bx = x - totalW;
                keel::f64 baseY = y;
                if (valign == TextVAlign::Top) baseY = y + tickCapH;
                else if (valign == TextVAlign::Middle) baseY = y + tickCapH * 0.36;
                addAlignedText(out, "10", bx, baseY, tickFS, col,
                               RenderHAlign::Left, TextVAlign::Baseline, false, ax.fontBold, ax.fontName, ax.fontItalic);
                addAlignedText(out, expStr, bx + wBase, baseY - tickCapH * 0.48, expFS, col,
                               RenderHAlign::Left, TextVAlign::Baseline, false, ax.fontBold, ax.fontName, ax.fontItalic);
                return totalW;
            }
        }
        const keel::String lab = !explicitLab.empty() ? keel::String::from(explicitLab) : tickLabel(v);
        return addAlignedText(out, lab, x, y, tickFS, col, halign, valign, false, ax.fontBold, ax.fontName, ax.fontItalic);
    };

    if (ax.axisVisible && !has3d) {
        if (ax.yyEnabled) {
            if (ax.boxOn)
                addLine(out, {tf.plot.x0, tf.plot.x1}, {tf.plot.y0, tf.plot.y0}, kAxisCol, boxW);
            addLine(out, {tf.plot.x0, tf.plot.x1}, {tf.plot.y1, tf.plot.y1}, kAxisCol, boxW);
            addLine(out, {tf.plot.x0, tf.plot.x0}, {tf.plot.y0, tf.plot.y1}, leftYCol, boxW);
            addLine(out, {tf.plot.x1, tf.plot.x1}, {tf.plot.y0, tf.plot.y1}, rightYCol, boxW);
        } else if (ax.boxOn) {
            addLine(out, {tf.plot.x0, tf.plot.x1, tf.plot.x1, tf.plot.x0, tf.plot.x0},
                    {tf.plot.y0, tf.plot.y0, tf.plot.y1, tf.plot.y1, tf.plot.y0}, kAxisCol, boxW);
        } else {
            addLine(out, {tf.plot.x0, tf.plot.x1}, {tf.plot.y1, tf.plot.y1}, kAxisCol, boxW);
            addLine(out, {tf.plot.x0, tf.plot.x0}, {tf.plot.y0, tf.plot.y1}, kAxisCol, boxW);
        }

        const keel::f64 plotWPt = (tf.plot.x1 - tf.plot.x0) / keel::max(uiScale, 1e-6);
        const bool thinLogX = tf.xr.log && ax.xTickLabels.empty() && tx.size() >= 4
                              && (plotWPt / keel::as<keel::f64>(tx.size() - 1) < 68.0);
        for (keel::usize k = 0; k < tx.size(); ++k) {
            const keel::f64 v = tx[k];
            if (v < tf.xr.lo - xEps || v > tf.xr.hi + xEps) continue;
            const keel::f64 p = tf.X(v);
            addLine(out, {p, p}, {tf.plot.y1, tf.plot.y1 - tickLen}, kAxisCol, boxW);
            if (thinLogX && (k % 2 == 1))
                continue;
            keel::String customLab;
            if (k < ax.xTickLabels.size()) customLab = ax.xTickLabels[k].clone();
            else if (ax.xTickFormat.size() > 1 && ax.xTickFormat[0] == '%')
                customLab = formatTickSpec(ax.xTickFormat.as_ref(), v);
            if (keel::abs(ax.xTickRotation) > 1e-3) {
                const keel::String lab = !customLab.empty() ? customLab.clone() : tickLabel(v);
                keel::String dec = decodeTexToUtf8(lab);
                const keel::f64 tw = measureTextWidthPx(dec, tickFS, ax.fontBold, ax.fontItalic, ax.fontName);
                const keel::f64 rad = ax.xTickRotation * (keel::kPi / 180.0);
                const keel::f64 cs = keel::cos(rad), sn = keel::sin(rad);
                const keel::f64 rotTopY = tf.plot.y1 + tickGap + 1.5 * uiScale;
                keel::f64 ox = p, oy = rotTopY;
                if (ax.xTickRotation > 0.0 && ax.xTickRotation < 180.0) {
                    // Anchor visual top-right corner of rotated glyph box at (p, rotTopY).
                    ox = p - tw * cs + tickCapH * sn;
                    oy = rotTopY + tw * sn + tickCapH * cs;
                } else {
                    // Anchor visual top-left corner of rotated glyph box at (p, rotTopY).
                    ox = p + tickCapH * sn;
                    oy = rotTopY + tickCapH * cs;
                }
                Cmd cmd;
                cmd.kind = Cmd::Kind::Text;
                cmd.text = keel::move(dec);
                cmd.x = ox; cmd.y = oy;
                cmd.fontSize = tickFS;
                cmd.color = kTextCol;
                cmd.rotDeg = ax.xTickRotation;
                cmd.rot90 = (keel::abs(ax.xTickRotation - 90.0) < 1e-3);
                cmd.bold = ax.fontBold;
                cmd.italic = ax.fontItalic;
                cmd.fontFamily = ax.fontName.clone();
                out.push_back(keel::move(cmd));
            } else {
                drawLogOrPlainTick(v, tf.xr.log, customLab.as_ref(), p, tf.plot.y1 + tickGap,
                                   kTextCol, RenderHAlign::Center, TextVAlign::Top);
            }
        }

        keel::f64 maxYTickW = 0.0;
        for (keel::usize k = 0; k < ty.size(); ++k) {
            const keel::f64 v = ty[k];
            if (v < tf.yr.lo - yEps || v > tf.yr.hi + yEps) continue;
            const keel::f64 p = tf.Y(v);
            addLine(out, {tf.plot.x0, tf.plot.x0 + tickLen}, {p, p}, leftYCol, boxW);
            keel::String customLab;
            if (k < ax.yTickLabels.size()) customLab = ax.yTickLabels[k].clone();
            else if (ax.yTickFormat.size() > 1 && ax.yTickFormat[0] == '%')
                customLab = formatTickSpec(ax.yTickFormat.as_ref(), v);
            const keel::f64 tw = drawLogOrPlainTick(v, tf.yr.log, customLab.as_ref(), tf.plot.x0 - tickGap, p,
                                                    leftYTextCol, RenderHAlign::Right, TextVAlign::Middle);
            if (tw > maxYTickW) maxYTickW = tw;
        }

        if (ax.yyEnabled) {
            const keel::f64 plotHPt = (tf.plot.y1 - tf.plot.y0) / keel::max(uiScale, 1e-6);
            const auto ty2 = tf.yr2.log ? logTicks(tf.yr2.lo, tf.yr2.hi)
                                        : niceTicksForAxis(tf.yr2.lo, tf.yr2.hi, plotHPt, false);
            keel::f64 maxY2W = 0.0;
            for (keel::f64 v : ty2) {
                const keel::f64 p = tf.Y2(v);
                addLine(out, {tf.plot.x1 - tickLen, tf.plot.x1}, {p, p}, rightYCol, boxW);
                const keel::f64 tw = drawLogOrPlainTick(v, tf.yr2.log, {}, tf.plot.x1 + tickGap, p,
                                                        rightYTextCol, RenderHAlign::Left, TextVAlign::Middle);
                if (tw > maxY2W) maxY2W = tw;
            }
            if (!ax.ylabel2.empty()) {
                keel::f64 yl2FS = 0.0;
                bool yl2Bold = false, yl2Italic = false;
                keel::StringRef yl2Fam;
                resolveLabelFont(ax.ylabel2Font, yl2FS, yl2Bold, yl2Italic, yl2Fam);
                const keel::f64 yl2CapH = fontCapHeightPx(yl2FS, yl2Bold, yl2Italic, yl2Fam);
                addAlignedText(out, ax.ylabel2, tf.plot.x1 + tickGap + maxY2W + 10.0 * uiScale + yl2CapH,
                               (tf.plot.y0 + tf.plot.y1) * 0.5, yl2FS, rightYTextCol,
                               RenderHAlign::Center, TextVAlign::Baseline, true, yl2Bold, yl2Fam, yl2Italic);
            }
        }

        if (!ax.xlabel.empty()) {
            keel::f64 xlFS = 0.0;
            bool xlBold = false, xlItalic = false;
            keel::StringRef xlFam;
            resolveLabelFont(ax.xlabelFont, xlFS, xlBold, xlItalic, xlFam);
            addAlignedText(out, ax.xlabel, (tf.plot.x0 + tf.plot.x1) * 0.5,
                           tf.plot.y1 + tickGap + tickCapH + 6.0 * uiScale, xlFS, kTextCol,
                           RenderHAlign::Center, TextVAlign::Top, false, xlBold, xlFam, xlItalic);
        }
        if (!ax.ylabel.empty()) {
            keel::f64 ylFS = 0.0;
            bool ylBold = false, ylItalic = false;
            keel::StringRef ylFam;
            resolveLabelFont(ax.ylabelFont, ylFS, ylBold, ylItalic, ylFam);
            addAlignedText(out, ax.ylabel, tf.plot.x0 - tickGap - maxYTickW - 7.0 * uiScale,
                           (tf.plot.y0 + tf.plot.y1) * 0.5, ylFS, leftYTextCol,
                           RenderHAlign::Center, TextVAlign::Baseline, true, ylBold, ylFam, ylItalic);
        }
    }

    renderTitleAndSubtitle(ax, tf.plot, uiScale, ptToPx, out);
}

void computeAxesBounds(const RenderAxes &ax, PlotTransform &tf, bool &has3dOut)
{
    keel::f64 xlo = +keel::kInf, xhi = -keel::kInf;
    keel::f64 ylo = +keel::kInf, yhi = -keel::kInf;
    keel::f64 y2lo = +keel::kInf, y2hi = -keel::kInf;
    keel::i32 imgCount = 0, seriesCount = 0;
    has3dOut = false;

    for (const auto &ds : ax.datasets) {
        if (!ds.visible) continue;
        if (is3dDataset(ds)) { has3dOut = true; continue; }
        if (ds.kind == RenderChartKind::ImageIndexed || ds.kind == RenderChartKind::ImageRgb) {
            ++imgCount;
            keel::f64 e0 = 0.0, e1 = 1.0, pd = 0.5;
            imageEdges(ds.x.as_ref(), ds.imageCols ? ds.imageCols : 1, e0, e1, pd);
            xlo = keel::min(xlo, e0 - pd); xhi = keel::max(xhi, e1 + pd);
            imageEdges(ds.y.as_ref(), ds.imageRows ? ds.imageRows : 1, e0, e1, pd);
            ylo = keel::min(ylo, e0 - pd); yhi = keel::max(yhi, e1 + pd);
            continue;
        }
        if (ds.kind == RenderChartKind::Text) continue;
        ++seriesCount;

        if (ds.kind == RenderChartKind::Bar && ds.barHorizontal) {
            // Horizontal barh: XData holds categories (Y axis), YData holds values (X axis).
            if (!ds.y.empty()) {
                keel::f64 a = 0.0, b = 0.0;
                dataRange(ds.y.as_ref(), a, b);
                xlo = keel::min(xlo, keel::min(a, ds.baseValue));
                xhi = keel::max(xhi, keel::max(b, ds.baseValue));
            }
            if (!ds.x.empty()) {
                keel::f64 a = 0.0, b = 0.0;
                dataRange(ds.x.as_ref(), a, b);
                const bool isRightY = ax.yyEnabled && ds.rightYAxis;
                keel::f64 &curYlo = isRightY ? y2lo : ylo;
                keel::f64 &curYhi = isRightY ? y2hi : yhi;
                curYlo = keel::min(curYlo, a - 0.5);
                curYhi = keel::max(curYhi, b + 0.5);
            }
            continue;
        }

        if (!ds.x.empty()) {
            keel::f64 a = 0.0, b = 0.0;
            dataRange(ds.x.as_ref(), a, b);
            xlo = keel::min(xlo, a); xhi = keel::max(xhi, b);
        } else if (ds.kind == RenderChartKind::Contour && ds.zCols > 0) {
            xlo = keel::min(xlo, 1.0); xhi = keel::max(xhi, keel::as<keel::f64>(ds.zCols));
        } else if (!ds.y.empty()) {
            xlo = keel::min(xlo, 1.0); xhi = keel::max(xhi, keel::as<keel::f64>(ds.y.size()));
        }

        const bool isRightY = ax.yyEnabled && ds.rightYAxis;
        keel::f64 &curYlo = isRightY ? y2lo : ylo;
        keel::f64 &curYhi = isRightY ? y2hi : yhi;
        if (!ds.y.empty()) {
            keel::f64 a = 0.0, b = 0.0;
            dataRange(ds.y.as_ref(), a, b);
            curYlo = keel::min(curYlo, a); curYhi = keel::max(curYhi, b);
        } else if (ds.kind == RenderChartKind::Contour && ds.zRows > 0) {
            curYlo = keel::min(curYlo, 1.0); curYhi = keel::max(curYhi, keel::as<keel::f64>(ds.zRows));
        }
        if (ds.kind == RenderChartKind::Quiver) {
            const keel::f64 qScale = computeQuiverScale(ds);
            const keel::usize nq = keel::min(ds.x.size(), ds.y.size());
            for (keel::usize k = 0; k < nq && k < ds.u.size(); ++k) {
                const keel::f64 tx = ds.x[k] + ds.u[k] * qScale;
                if (keel::is_finite(tx)) { xlo = keel::min(xlo, tx); xhi = keel::max(xhi, tx); }
            }
            for (keel::usize k = 0; k < nq && k < ds.v.size(); ++k) {
                const keel::f64 ty = ds.y[k] + ds.v[k] * qScale;
                if (keel::is_finite(ty)) { curYlo = keel::min(curYlo, ty); curYhi = keel::max(curYhi, ty); }
            }
        }
        if (ds.kind == RenderChartKind::ErrorBar) {
            for (keel::usize k = 0; k < ds.eNeg.size() && k < ds.y.size(); ++k)
                curYlo = keel::min(curYlo, ds.y[k] - ds.eNeg[k]);
            for (keel::usize k = 0; k < ds.ePos.size() && k < ds.y.size(); ++k)
                curYhi = keel::max(curYhi, ds.y[k] + ds.ePos[k]);
        }
        if (ds.kind == RenderChartKind::Stem) {
            curYlo = keel::min(curYlo, 0.0); curYhi = keel::max(curYhi, 0.0);
        }
    }

    if (!(xhi > xlo))  { xlo = 0.0; xhi = 1.0; }
    if (!(yhi > ylo))  { const keel::f64 m = keel::is_finite(ylo)  ? ylo  : 0.5; ylo  = m - 0.5; yhi  = m + 0.5; }
    if (!(y2hi > y2lo)){ const keel::f64 m = keel::is_finite(y2lo) ? y2lo : 0.5; y2lo = m - 0.5; y2hi = m + 0.5; }
    if (ax.hasXLim)  { xlo = ax.xLo;   xhi = ax.xHi; }
    if (ax.hasYLim)  { ylo = ax.yLo;   yhi = ax.yHi; }
    if (ax.hasY2Lim) { y2lo = ax.y2Lo; y2hi = ax.y2Hi; }

    auto padAuto = [](keel::f64 &lo, keel::f64 &hi, bool explicitLim) {
        if (explicitLim) return;
        const keel::f64 d = (hi - lo) * 0.05;
        lo -= d; hi += d;
    };
    if (!(imgCount > 0 && seriesCount == 0)) {
        padAuto(xlo, xhi, ax.hasXLim);
        padAuto(ylo, yhi, ax.hasYLim);
        padAuto(y2lo, y2hi, ax.hasY2Lim);
    }
    if (ax.xLog)  { xlo  = keel::max(xlo,  1e-12); if (!(xhi  > xlo))  xhi  = xlo  * 100.0; }
    if (ax.yLog)  { ylo  = keel::max(ylo,  1e-12); if (!(yhi  > ylo))  yhi  = ylo  * 100.0; }
    if (ax.y2Log) { y2lo = keel::max(y2lo, 1e-12); if (!(y2hi > y2lo)) y2hi = y2lo * 100.0; }

    tf.xr  = AxisRange{xlo, xhi, ax.xLog};
    tf.yr  = AxisRange{ylo, yhi, ax.yLog};
    tf.yr2 = AxisRange{y2lo, y2hi, ax.y2Log};
}

void renderCartesianAxes(const RenderAxes &ax, Rect box, bool directPlotRect,
                         keel::f64 uiScale, keel::f64 ptToPx, keel::Array<Cmd> &out)
{
    keel::String cbSide = ax.colorbarLocation.clone();
    cbSide.to_ascii_lower_in_place();
    if (cbSide.size() > 7 && cbSide.substr(cbSide.size() - 7) == "outside")
        cbSide = keel::String::from(cbSide.substr(0, cbSide.size() - 7));
    if (cbSide.empty() || cbSide == "best")
        cbSide = ax.colorbarLocation.empty() ? keel::String{} : keel::String::from("east");

    Rect plot = box;
    if (directPlotRect) {
        if (!ax.subtitle.empty() && plot.y0 < 45.0 * uiScale) {
            plot.y0 += 8.0 * uiScale;
        } else if (ax.title.find('\n') != keel::kInvalidIndex && plot.y0 < 45.0 * uiScale) {
            plot.y0 += 6.4 * uiScale;
        }
    } else {
        keel::f64 ml = 64.0, mr = 14.0, mt = 20.0, mb = 48.0;
        if (!ax.title.empty()) mt += 18.0;
        if (!ax.subtitle.empty()) mt += 14.0;
        if (!cbSide.empty() && cbSide != "none") {
            if (cbSide == "east")       mr += 48.0;
            else if (cbSide == "west")  ml += 48.0;
            else if (cbSide == "south") mb += 48.0;
            else if (cbSide == "north") mt += 34.0;
        }
        if (ax.yyEnabled) mr += 48.0;
        plot = Rect{box.x0 + ml, box.y0 + mt, box.x1 - mr, box.y1 - mb};
        if (!ax.axisVisible) {
            plot = Rect{box.x0 + 4.0, box.y0 + 4.0, box.x1 - 4.0, box.y1 - 4.0};
            if (!ax.title.empty()) plot.y0 += 18.0;
        }
    }

    if (ax.polar) {
        renderPolarAxes(ax, plot, uiScale, ptToPx, out);
        return;
    }

    PlotTransform tf;
    tf.plot = plot;
    bool has3d = false;
    computeAxesBounds(ax, tf, has3d);

    auto shrinkPlotToAspect = [&](keel::f64 targetAspect) {
        const keel::f64 curW = tf.plot.x1 - tf.plot.x0;
        const keel::f64 curH = tf.plot.y1 - tf.plot.y0;
        if (!(targetAspect > 0.0) || !(curW > 0.0) || !(curH > 0.0))
            return;
        const keel::f64 pxAspect = curW / curH;
        if (pxAspect > targetAspect) {
            const keel::f64 w = curH * targetAspect;
            const keel::f64 cx = (tf.plot.x0 + tf.plot.x1) * 0.5;
            tf.plot.x0 = cx - w * 0.5; tf.plot.x1 = cx + w * 0.5;
        } else {
            const keel::f64 h = curW / targetAspect;
            const keel::f64 cy = (tf.plot.y0 + tf.plot.y1) * 0.5;
            tf.plot.y0 = cy - h * 0.5; tf.plot.y1 = cy + h * 0.5;
        }
    };

    if (ax.hasPlotBoxAspectRatio && ax.plotBoxAspectX > 0.0 && ax.plotBoxAspectY > 0.0) {
        shrinkPlotToAspect(ax.plotBoxAspectX / ax.plotBoxAspectY);
    } else if (ax.hasDataAspectRatio && ax.dataAspectX > 0.0 && ax.dataAspectY > 0.0
               && !tf.xr.log && !tf.yr.log) {
        const keel::f64 darRatio = ax.dataAspectX / ax.dataAspectY;
        const keel::f64 curW = tf.plot.x1 - tf.plot.x0;
        const keel::f64 curH = tf.plot.y1 - tf.plot.y0;
        const keel::f64 dx = tf.xr.hi - tf.xr.lo;
        const keel::f64 dy = tf.yr.hi - tf.yr.lo;
        if (curW > 0.0 && curH > 0.0 && dx > 0.0 && dy > 0.0) {
            if (ax.dataAspectExpandLimits) {
                const keel::f64 targetDataAspect = darRatio * (curW / curH);
                const keel::f64 curDataAspect = dx / dy;
                if (curDataAspect < targetDataAspect * (1.0 - 1e-6)) {
                    const keel::f64 cx = 0.5 * (tf.xr.lo + tf.xr.hi);
                    const keel::f64 half = 0.5 * dy * targetDataAspect;
                    tf.xr.lo = cx - half;
                    tf.xr.hi = cx + half;
                } else if (curDataAspect > targetDataAspect * (1.0 + 1e-6)) {
                    const keel::f64 cy = 0.5 * (tf.yr.lo + tf.yr.hi);
                    const keel::f64 half = 0.5 * dx / targetDataAspect;
                    tf.yr.lo = cy - half;
                    tf.yr.hi = cy + half;
                }
            } else {
                shrinkPlotToAspect((dx / dy) / darRatio);
            }
        }
    }

    tf.px0 = tf.plot.x0; tf.px1 = tf.plot.x1;
    tf.py0 = tf.plot.y1; tf.py1 = tf.plot.y0;
    if (ax.xReverse) keel::swap(tf.px0, tf.px1);
    if (ax.yReverse) keel::swap(tf.py0, tf.py1);

    const keel::f64 rawFsScale = keel::max(0.6, (ax.fontSize > 0.0 ? ax.fontSize : 10.0) / 10.0);
    const keel::f64 xFsScale = 1.0 + 0.95 * (rawFsScale - 1.0);
    const keel::f64 yFsScale = 1.0 + 0.35 * (rawFsScale - 1.0);
    const bool isMonoAx = ax.fontName.equals_ignore_ascii_case("courier")
                          || ax.fontName.equals_ignore_ascii_case("courier new")
                          || ax.fontName.equals_ignore_ascii_case("fixedwidth")
                          || ax.fontName.equals_ignore_ascii_case("monospace");
    const keel::f64 plotWPt = (tf.plot.x1 - tf.plot.x0) / (keel::max(uiScale, 1e-6) * xFsScale * (isMonoAx ? 1.18 : 1.0));
    const keel::f64 plotHPt = (tf.plot.y1 - tf.plot.y0) / (keel::max(uiScale, 1e-6) * yFsScale);
    const keel::Array<keel::f64> tx = !ax.xTicks.empty()
                                          ? ax.xTicks.clone()
                                          : (tf.xr.log ? logTicks(tf.xr.lo, tf.xr.hi)
                                                       : niceTicksForAxis(tf.xr.lo, tf.xr.hi, plotWPt, true));
    const keel::Array<keel::f64> ty = !ax.yTicks.empty()
                                          ? ax.yTicks.clone()
                                          : (tf.yr.log ? logTicks(tf.yr.lo, tf.yr.hi)
                                                       : niceTicksForAxis(tf.yr.lo, tf.yr.hi, plotHPt, false));
    if (!has3d)
        renderAxesGrid(ax, tf, tx.as_ref(), ty.as_ref(), uiScale, out);

    // Images under lines
    for (const auto &ds : ax.datasets) {
        if (!ds.visible || (ds.kind != RenderChartKind::ImageIndexed && ds.kind != RenderChartKind::ImageRgb))
            continue;
        const keel::usize cols = ds.imageCols ? ds.imageCols : 1;
        const keel::usize rows = ds.imageRows ? ds.imageRows : 1;
        keel::f64 xe0 = 0.0, xe1 = 1.0, ye0 = 0.0, ye1 = 1.0, pd = 0.5;
        imageEdges(ds.x.as_ref(), cols, xe0, xe1, pd);
        imageEdges(ds.y.as_ref(), rows, ye0, ye1, pd);

        Cmd c;
        c.kind = Cmd::Kind::Image;
        c.img = ds.imagePixels.clone();
        c.imgW = keel::as<keel::i32>(cols);
        c.imgH = keel::as<keel::i32>(rows);
        if (ds.kind == RenderChartKind::ImageRgb) {
            c.rgbDirect = true;
        } else {
            c.qLo = ds.cmin; c.qHi = ds.cmax;
            c.climLo = ax.hasCLim ? ax.cLo : ds.cmin;
            c.climHi = ax.hasCLim ? ax.cHi : ds.cmax;
            c.cmap = ax.colormapName.empty() ? keel::String::from("parula") : ax.colormapName.clone();
            c.customCmap = ax.customColormap.clone();
        }
        c.xs.push_back(tf.X(xe0)); c.xs.push_back(tf.X(xe1));
        c.ys.push_back(tf.Y(ye0)); c.ys.push_back(tf.Y(ye1));
        out.push_back(keel::move(c));
    }

    if (has3d)
        render3dContent(ax, tf.plot, uiScale, ptToPx, out);
    render2dSeries(ax, tf, uiScale, ptToPx, out);

    for (const auto &ds : ax.datasets) {
        if (!ds.visible || ds.kind != RenderChartKind::Text || ds.x.empty() || ds.y.empty())
            continue;
        const keel::StringRef tFam = !ds.fontName.empty() ? ds.fontName.as_ref() : ax.fontName.as_ref();
        addAlignedText(out, ds.label, tf.X(ds.x[0]), tf.Y(ds.y[0]),
                       ds.fontSize * ptToPx, ds.color,
                       ds.halign, TextVAlign::Middle, false, ds.fontBold, tFam, ds.fontItalic);
    }

    renderAxesChrome(ax, tf, tx.as_ref(), ty.as_ref(), has3d, uiScale, ptToPx, out);
    keel::f64 rightXTickOverhangPx = 0.0;
    if (ax.axisVisible && !has3d && !tx.empty()) {
        const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
        const keel::f64 tickFS = baseFS * ptToPx;
        const keel::f64 plotW = tf.plot.x1 - tf.plot.x0;
        const keel::f64 xEps = (tf.xr.hi - tf.xr.lo) * 1e-6;
        if (plotW > 0.0) {
            for (keel::usize k = 0; k < tx.size(); ++k) {
                const keel::f64 v = tx[k];
                if (v < tf.xr.lo - xEps || v > tf.xr.hi + xEps)
                    continue;
                const keel::f64 u = (tf.X(v) - tf.plot.x0) / plotW;
                keel::String lab;
                if (k < ax.xTickLabels.size())
                    lab = ax.xTickLabels[k].clone();
                else if (ax.xTickFormat.size() > 1 && ax.xTickFormat[0] == '%')
                    lab = formatTickSpec(ax.xTickFormat.as_ref(), v);
                else
                    lab = tickLabel(v);
                const keel::f64 over = gfx::layout::tickLabelRightOverhangPx(
                    lab, u, plotW, tickFS, ax.fontBold, ax.fontItalic, ax.fontName, ax.xTickRotation);
                if (over > rightXTickOverhangPx)
                    rightXTickOverhangPx = over;
            }
        }
    }
    renderColorbar(ax, tf.plot, cbSide.as_ref(), rightXTickOverhangPx, uiScale, ptToPx, out);
    renderLegend(ax, tf.plot, uiScale, ptToPx, out);
}

void renderFigureAnnotations(const FigureState &fig, keel::i32 W, keel::i32 H,
                             keel::f64 uiScale, keel::f64 ptToPx, keel::Array<Cmd> &out)
{
    for (const auto &an : fig.annotations) {
        const keel::f64 ax0 = an.x1 * keel::as<keel::f64>(W);
        const keel::f64 ay0 = (1.0 - an.y1) * keel::as<keel::f64>(H);
        const keel::f64 ax1 = an.x2 * keel::as<keel::f64>(W);
        const keel::f64 ay1 = (1.0 - an.y2) * keel::as<keel::f64>(H);
        const keel::f64 strokeW = keel::max(0.75, 0.75 * uiScale);

        if (an.type == "line" || an.type == "arrow" || an.type == "textarrow") {
            addLine(out, {ax0, ax1}, {ay0, ay1}, an.color, strokeW);
            if (an.type != "line") {
                const keel::f64 dx = ax1 - ax0, dy = ay1 - ay0;
                const keel::f64 len = keel::hypot(dx, dy);
                if (len > 1e-9) {
                    const keel::f64 hl = keel::max(4.0 * uiScale, len * 0.12);
                    const keel::f64 ux = dx / len, uy = dy / len;
                    const keel::f64 c1 = keel::cos(0.45), s1 = keel::sin(0.45);
                    addLine(out, {ax1 - hl * (ux * c1 - uy * s1), ax1},
                            {ay1 - hl * (uy * c1 + ux * s1), ay1}, an.color, strokeW);
                    addLine(out, {ax1 - hl * (ux * c1 + uy * s1), ax1},
                            {ay1 - hl * (uy * c1 - ux * s1), ay1}, an.color, strokeW);
                }
            }
            if (an.type == "textarrow" && !an.text.empty()) {
                addAlignedText(out, an.text, ax0 - 6.0 * uiScale, ay0,
                               an.fontSize * ptToPx, an.color, RenderHAlign::Right, TextVAlign::Middle,
                               false, an.fontBold, an.fontName, an.fontItalic);
            }
        } else if (an.type == "rectangle" || an.type == "textbox") {
            const keel::f64 x0p = keel::min(ax0, ax1), x1p = keel::max(ax0, ax1);
            const keel::f64 y0p = keel::min(ay0, ay1), y1p = keel::max(ay0, ay1);
            if (an.hasFaceColor)
                addPoly(out, {x0p, x1p, x1p, x0p}, {y0p, y0p, y1p, y1p}, an.faceColor, true);
            addLine(out, {x0p, x1p, x1p, x0p, x0p}, {y0p, y0p, y1p, y1p, y0p}, an.color, strokeW);
            if (an.type == "textbox" && !an.text.empty()) {
                addAlignedText(out, an.text, x0p + 6.0 * uiScale, (y0p + y1p) * 0.5,
                               an.fontSize * ptToPx, kTextCol, RenderHAlign::Left, TextVAlign::Middle,
                               false, an.fontBold, an.fontName, an.fontItalic);
            }
        } else if (an.type == "ellipse") {
            const keel::f64 cx = (ax0 + ax1) * 0.5, cy = (ay0 + ay1) * 0.5;
            const keel::f64 rx = keel::abs(ax1 - ax0) * 0.5, ry = keel::abs(ay1 - ay0) * 0.5;
            keel::Array<keel::f64> ex, ey;
            ex.reserve(65); ey.reserve(65);
            for (keel::i32 k = 0; k <= 64; ++k) {
                const keel::f64 t = keel::kTau * keel::as<keel::f64>(k) / 64.0;
                ex.push_back(cx + rx * keel::cos(t));
                ey.push_back(cy + ry * keel::sin(t));
            }
            if (an.hasFaceColor) addPoly(out, ex, ey, an.faceColor, true);
            addLine(out, ex, ey, an.color, strokeW);
        }
    }
}

} // namespace

// ── Shared display-list primitives ───────────────────────────────────
void addLine(keel::Array<Cmd> &out, keel::ArrayRef<keel::f64> xs,
             keel::ArrayRef<keel::f64> ys, RenderRgb c, keel::f64 w,
             RenderLineStyle ls)
{
    const keel::usize n = keel::min(xs.size(), ys.size());
    if (n < 2 || ls == RenderLineStyle::None)
        return;
    for (keel::usize i = 0; i < n; ++i) {
        if (!keel::is_finite(xs[i]) || !keel::is_finite(ys[i]))
            return;
    }
    Cmd cmd;
    cmd.kind = Cmd::Kind::Line;
    cmd.xs.reserve(n);
    for (keel::usize i = 0; i < n; ++i) cmd.xs.push_back(xs[i]);
    cmd.ys.reserve(n);
    for (keel::usize i = 0; i < n; ++i) cmd.ys.push_back(ys[i]);
    cmd.color = c;
    cmd.width = w;
    cmd.lineStyle = ls;
    out.push_back(keel::move(cmd));
}

void addLine(keel::Array<Cmd> &out, std::initializer_list<keel::f64> xs,
             std::initializer_list<keel::f64> ys, RenderRgb c, keel::f64 w,
             RenderLineStyle ls)
{
    addLine(out, keel::ArrayRef<keel::f64>(xs.begin(), xs.size()),
            keel::ArrayRef<keel::f64>(ys.begin(), ys.size()), c, w, ls);
}

void addClippedLine(keel::Array<Cmd> &out, keel::ArrayRef<keel::f64> xs,
                    keel::ArrayRef<keel::f64> ys, const Rect &clip, RenderRgb c,
                    keel::f64 w, RenderLineStyle ls)
{
    if (xs.size() < 2 || ys.size() < 2 || ls == RenderLineStyle::None)
        return;
    const keel::usize n = keel::min(xs.size(), ys.size());
    keel::Array<keel::f64> runX, runY;
    auto flush = [&]() {
        if (runX.size() >= 2)
            addLine(out, runX, runY, c, w, ls);
        runX.clear();
        runY.clear();
    };
    for (keel::usize i = 0; i + 1 < n; ++i) {
        keel::f64 ax = xs[i], ay = ys[i];
        keel::f64 bx = xs[i + 1], by = ys[i + 1];
        if (!clipSegmentToRect(ax, ay, bx, by, clip)) {
            flush();
            continue;
        }
        if (runX.empty()) {
            runX.push_back(ax); runY.push_back(ay);
        } else if (keel::abs(runX.back() - ax) > 1e-4 || keel::abs(runY.back() - ay) > 1e-4) {
            flush();
            runX.push_back(ax); runY.push_back(ay);
        }
        runX.push_back(bx); runY.push_back(by);
    }
    flush();
}

void addClippedSeg(keel::Array<Cmd> &out, keel::f64 x0, keel::f64 y0,
                   keel::f64 x1, keel::f64 y1, const Rect &clip, RenderRgb c,
                   keel::f64 w, RenderLineStyle ls)
{
    if (ls == RenderLineStyle::None) return;
    if (!clipSegmentToRect(x0, y0, x1, y1, clip)) return;
    addLine(out, {x0, x1}, {y0, y1}, c, w, ls);
}

void addPoly(keel::Array<Cmd> &out, keel::ArrayRef<keel::f64> xs,
             keel::ArrayRef<keel::f64> ys, RenderRgb c, bool fill)
{
    const keel::usize n = keel::min(xs.size(), ys.size());
    if (n < 2) return;
    for (keel::usize i = 0; i < n; ++i) {
        if (!keel::is_finite(xs[i]) || !keel::is_finite(ys[i]))
            return;
    }
    Cmd cmd;
    cmd.kind = Cmd::Kind::Poly;
    cmd.xs.reserve(n);
    for (keel::usize i = 0; i < n; ++i) cmd.xs.push_back(xs[i]);
    cmd.ys.reserve(n);
    for (keel::usize i = 0; i < n; ++i) cmd.ys.push_back(ys[i]);
    cmd.color = c;
    cmd.fill = fill;
    cmd.width = 1.0;
    out.push_back(keel::move(cmd));
}

void addPoly(keel::Array<Cmd> &out, std::initializer_list<keel::f64> xs,
             std::initializer_list<keel::f64> ys, RenderRgb c, bool fill)
{
    addPoly(out, keel::ArrayRef<keel::f64>(xs.begin(), xs.size()),
            keel::ArrayRef<keel::f64>(ys.begin(), ys.size()), c, fill);
}

void addMarker(keel::Array<Cmd> &out, keel::f64 x, keel::f64 y, keel::f64 size,
               RenderRgb edgeColor, keel::StringRef kind, bool hasFill,
               RenderRgb fillColor, bool noEdge, keel::f64 strokeW)
{
    if (!keel::is_finite(x) || !keel::is_finite(y) || !keel::is_finite(size))
        return;
    Cmd cmd;
    cmd.kind = Cmd::Kind::Mark;
    cmd.x = x; cmd.y = y;
    cmd.width = size;
    cmd.strokeWidth = strokeW;
    cmd.color = edgeColor;
    cmd.fillColor = fillColor;
    cmd.text = keel::String::from(kind);
    cmd.fill = hasFill;
    cmd.noEdge = noEdge;
    out.push_back(keel::move(cmd));
}

namespace {

struct TexRun {
    keel::String text;
    keel::i8 script = 0; // 0 = normal, +1 = superscript, -1 = subscript
};

keel::Array<TexRun> parseTexScriptRuns(keel::StringRef line)
{
    keel::Array<TexRun> runs;
    keel::String cur;
    auto flushCur = [&]() {
        if (!cur.empty()) {
            runs.push_back(TexRun{keel::move(cur), 0});
            cur = keel::String{};
        }
    };
    keel::usize i = 0;
    while (i < line.size()) {
        if (line[i] == '\\' && i + 1 < line.size()
            && (line[i + 1] == '^' || line[i + 1] == '_' || line[i + 1] == '{' || line[i + 1] == '}')) {
            cur.push_back(line[i + 1]);
            i += 2;
            continue;
        }
        if ((line[i] == '^' || line[i] == '_') && i + 1 < line.size()) {
            const keel::i8 sc = (line[i] == '^') ? 1 : -1;
            keel::String body;
            keel::usize next = i + 1;
            if (line[next] == '{') {
                ++next;
                keel::i32 depth = 1;
                const keel::usize start = next;
                while (next < line.size() && depth > 0) {
                    if (line[next] == '{') ++depth;
                    else if (line[next] == '}') --depth;
                    if (depth > 0) ++next;
                }
                body = keel::String::from(line.substr(start, next - start));
                if (next < line.size() && line[next] == '}') ++next;
            } else {
                const keel::usize start = next;
                (void)keel::utf8_decode_next(line, next);
                body = keel::String::from(line.substr(start, next - start));
            }
            if (!body.empty()) {
                flushCur();
                runs.push_back(TexRun{keel::move(body), sc});
                i = next;
                continue;
            }
        }
        cur.push_back(line[i]);
        ++i;
    }
    flushCur();
    return runs;
}

} // anonymous namespace

keel::f64 addAlignedText(keel::Array<Cmd> &out, keel::StringRef rawText,
                         keel::f64 anchorX, keel::f64 anchorY,
                         keel::f64 fontSizePx, RenderRgb color,
                         RenderHAlign halign, TextVAlign valign,
                         bool rot90, bool bold, keel::StringRef family, bool italic)
{
    if (rawText.empty()) return 0.0;
    keel::String decoded = decodeTexToUtf8(rawText);
    if (decoded.empty()) return 0.0;

    // Split on '\n' to support multiline titles, labels, and text() annotations.
    keel::Array<keel::StringRef> lines;
    keel::usize pos = 0;
    while (pos <= decoded.size()) {
        const keel::usize nl = decoded.find('\n', pos);
        keel::StringRef seg = (nl == keel::kInvalidIndex)
                                  ? decoded.substr(pos)
                                  : decoded.substr(pos, nl - pos);
        if (!seg.empty() && seg.back() == '\r')
            seg = seg.substr(0, seg.size() - 1);
        lines.push_back(seg);
        if (nl == keel::kInvalidIndex)
            break;
        pos = nl + 1;
    }
    if (lines.empty())
        return 0.0;

    const keel::f64 capH = fontCapHeightPx(fontSizePx, bold, italic, family);
    const keel::f64 lineStep = fontSizePx * 1.32;
    const keel::f64 nLines = keel::as<keel::f64>(lines.size());
    keel::f64 maxTw = 0.0;

    // When Baseline-aligned, lift the block if the bottom line has a subscript
    // so the subscript descent does not intrude into the margin below.
    keel::f64 baselineSubLift = 0.0;
    if (valign == TextVAlign::Baseline) {
        const keel::Array<TexRun> lastRuns = parseTexScriptRuns(lines.back());
        for (const TexRun &r : lastRuns) {
            if (r.script < 0) {
                baselineSubLift = capH * 0.30;
                break;
            }
        }
    }

    for (keel::usize li = 0; li < lines.size(); ++li) {
        const keel::Array<TexRun> runs = parseTexScriptRuns(lines[li]);
        if (runs.empty())
            continue;

        keel::Array<keel::f64> runWidths;
        runWidths.reserve(runs.size());
        keel::f64 tw = 0.0;
        for (const TexRun &r : runs) {
            const keel::f64 rfs = (r.script != 0) ? (fontSizePx * 0.72) : fontSizePx;
            const keel::f64 rw = measureTextWidthPx(r.text, rfs, bold, italic, family);
            runWidths.push_back(rw);
            tw += rw;
        }
        if (tw > maxTw)
            maxTw = tw;

        keel::f64 lineOff = -baselineSubLift;
        if (lines.size() > 1) {
            const keel::f64 idxF = keel::as<keel::f64>(li);
            if (valign == TextVAlign::Baseline)
                lineOff += -(nLines - 1.0 - idxF) * lineStep;
            else if (valign == TextVAlign::Top)
                lineOff += idxF * lineStep;
            else
                lineOff += (idxF - 0.5 * (nLines - 1.0)) * lineStep;
        }

        keel::f64 x = anchorX, y = anchorY;
        if (!rot90) {
            if (halign == RenderHAlign::Center) x -= tw * 0.5;
            else if (halign == RenderHAlign::Right) x -= tw;
            if (valign == TextVAlign::Top) y += capH;
            else if (valign == TextVAlign::Middle) y += capH * 0.36;
            y += lineOff;

            keel::f64 pen = 0.0;
            for (keel::usize ri = 0; ri < runs.size(); ++ri) {
                const TexRun &r = runs[ri];
                const keel::f64 rfs = (r.script != 0) ? (fontSizePx * 0.72) : fontSizePx;
                const keel::f64 dy = (r.script > 0) ? (-capH * 0.44)
                                   : (r.script < 0) ? (capH * 0.28) : 0.0;
                Cmd cmd;
                cmd.kind = Cmd::Kind::Text;
                cmd.text = r.text.clone();
                cmd.x = x + pen;
                cmd.y = y + dy;
                cmd.fontSize = rfs;
                cmd.color = color;
                cmd.rot90 = false;
                cmd.rotDeg = 0.0;
                cmd.bold = bold;
                cmd.italic = italic;
                cmd.fontFamily = keel::String::from(family);
                out.push_back(keel::move(cmd));
                pen += runWidths[ri];
            }
        } else {
            if (halign == RenderHAlign::Center) y += tw * 0.5;
            else if (halign == RenderHAlign::Right) y += tw;
            x += lineOff;

            keel::f64 pen = 0.0;
            for (keel::usize ri = 0; ri < runs.size(); ++ri) {
                const TexRun &r = runs[ri];
                const keel::f64 rfs = (r.script != 0) ? (fontSizePx * 0.72) : fontSizePx;
                const keel::f64 dx = (r.script > 0) ? (-capH * 0.44)
                                   : (r.script < 0) ? (capH * 0.28) : 0.0;
                Cmd cmd;
                cmd.kind = Cmd::Kind::Text;
                cmd.text = r.text.clone();
                cmd.x = x + dx;
                cmd.y = y - pen;
                cmd.fontSize = rfs;
                cmd.color = color;
                cmd.rot90 = true;
                cmd.rotDeg = 90.0;
                cmd.bold = bold;
                cmd.italic = italic;
                cmd.fontFamily = keel::String::from(family);
                out.push_back(keel::move(cmd));
                pen += runWidths[ri];
            }
        }
    }
    return maxTw;
}

void renderTitleAndSubtitle(const RenderAxes &ax, const Rect &plot,
                            keel::f64 uiScale, keel::f64 ptToPx, keel::Array<Cmd> &out)
{
    const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
    const keel::f64 titlePt = (ax.titleFont.hasCustom && ax.titleFont.sizePt > 0.0)
                                  ? ax.titleFont.sizePt
                                  : (baseFS * ax.titleFontSizeMultiplier);
    const keel::f64 subPt = (ax.subtitleFont.hasCustom && ax.subtitleFont.sizePt > 0.0)
                                ? ax.subtitleFont.sizePt
                                : (baseFS * ax.titleFontSizeMultiplier);
    const keel::f64 titleFS = titlePt * ptToPx;
    const keel::f64 subFS = subPt * ptToPx;
    const keel::StringRef titleFam = (ax.titleFont.hasCustom && !ax.titleFont.family.empty())
                                         ? ax.titleFont.family.as_ref() : ax.fontName.as_ref();
    const bool titleBold = ax.titleFont.hasCustom ? ax.titleFont.bold : ax.titleFontBold;
    const bool titleItalic = ax.titleFont.hasCustom ? ax.titleFont.italic : ax.fontItalic;
    const keel::StringRef subFam = (ax.subtitleFont.hasCustom && !ax.subtitleFont.family.empty())
                                       ? ax.subtitleFont.family.as_ref() : ax.fontName.as_ref();
    const bool subBold = ax.subtitleFont.hasCustom ? ax.subtitleFont.bold : ax.subtitleFontBold;
    const bool subItalic = ax.subtitleFont.hasCustom ? ax.subtitleFont.italic : ax.fontItalic;
    const keel::f64 cx = (plot.x0 + plot.x1) * 0.5;
    keel::f64 baseY = plot.y0 - gfx::layout::kAxisTitleGapPx * uiScale;

    if (!ax.subtitle.empty()) {
        addAlignedText(out, ax.subtitle, cx, baseY, subFS, kTextCol,
                       RenderHAlign::Center, TextVAlign::Baseline, false, subBold, subFam, subItalic);
        baseY -= fontCapHeightPx(subFS, subBold, subItalic, subFam) + 9.0 * uiScale;
    }
    if (!ax.title.empty()) {
        addAlignedText(out, ax.title, cx, baseY, titleFS, kTextCol,
                       RenderHAlign::Center, TextVAlign::Baseline, false, titleBold, titleFam, titleItalic);
    }
}

void renderLegend(const RenderAxes &ax, const Rect &plot,
                  keel::f64 uiScale, keel::f64 ptToPx, keel::Array<Cmd> &out)
{
    if (ax.legendLabels.empty() || !ax.legendVisible)
        return;

    const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
    const keel::f64 lgPt = (ax.legendFont.hasCustom && ax.legendFont.sizePt > 0.0)
                               ? ax.legendFont.sizePt : (baseFS * 0.9);
    const keel::StringRef lgFam = (ax.legendFont.hasCustom && !ax.legendFont.family.empty())
                                      ? ax.legendFont.family.as_ref() : ax.fontName.as_ref();
    const bool lgBold = ax.legendFont.hasCustom ? ax.legendFont.bold : false;
    const bool lgItalic = ax.legendFont.hasCustom ? ax.legendFont.italic : false;
    const keel::f64 lgFS = lgPt * ptToPx;
    const keel::f64 lgCapH = fontCapHeightPx(lgFS, lgBold, lgItalic, lgFam);
    const keel::f64 rowH = keel::max(lgCapH * 1.65, 14.0 * uiScale);
    const keel::f64 padX = 8.0 * uiScale, padY = 6.0 * uiScale;
    const keel::f64 swatchW = 28.0 * uiScale, gap = 7.0 * uiScale;

    keel::Array<keel::String> decodedLabels;
    decodedLabels.reserve(ax.legendLabels.size());
    keel::f64 maxTw = 0.0;
    for (const auto &raw : ax.legendLabels) {
        keel::String dec = decodeTexToUtf8(raw);
        maxTw = keel::max(maxTw, measureTextWidthPx(dec, lgFS, lgBold, lgItalic, lgFam));
        decodedLabels.push_back(keel::move(dec));
    }

    const keel::f64 wLegend = padX + swatchW + gap + maxTw + padX;
    const keel::f64 hLegend = padY + rowH * keel::as<keel::f64>(ax.legendLabels.size()) + padY;
    const keel::f64 margin = 8.0 * uiScale;
    const keel::String &loc = ax.legendLocation;
    const bool isOut = (loc.find("outside") != keel::kInvalidIndex);
    const bool hasN = (loc.find("north") != keel::kInvalidIndex);
    const bool hasS = (loc.find("south") != keel::kInvalidIndex);
    const bool hasE = (loc.find("east") != keel::kInvalidIndex);
    const bool hasW = (loc.find("west") != keel::kInvalidIndex);

    keel::f64 lx = plot.x1 - margin - wLegend;
    keel::f64 ly = plot.y0 + margin;
    if (isOut) {
        const keel::f64 outGap = 10.0 * uiScale;
        if (hasN && !hasE && !hasW) {
            lx = (plot.x0 + plot.x1 - wLegend) * 0.5;
            const keel::f64 titleClear = (ax.title.empty() ? 8.0 : 25.0) * uiScale;
            ly = plot.y0 - titleClear - hLegend;
        } else if (hasS && !hasE && !hasW) {
            lx = (plot.x0 + plot.x1 - wLegend) * 0.5;
            ly = plot.y1 + 28.0 * uiScale;
        } else if (hasW) {
            lx = plot.x0 - outGap - wLegend;
            ly = hasN ? plot.y0 : (hasS ? (plot.y1 - hLegend) : ((plot.y0 + plot.y1 - hLegend) * 0.5));
        } else {
            lx = plot.x1 + outGap;
            ly = hasN ? plot.y0 : (hasS ? (plot.y1 - hLegend) : ((plot.y0 + plot.y1 - hLegend) * 0.5));
        }
    } else {
        if (hasW) lx = plot.x0 + margin;
        else if (!hasE && (hasN || hasS)) lx = (plot.x0 + plot.x1 - wLegend) * 0.5;
        if (hasS) ly = plot.y1 - margin - hLegend;
        else if (!hasN && (hasE || hasW)) ly = (plot.y0 + plot.y1 - hLegend) * 0.5;
    }

    addPoly(out, {lx, lx + wLegend, lx + wLegend, lx},
            {ly, ly, ly + hLegend, ly + hLegend}, RenderRgb(255u, 255u, 255u), true);
    if (ax.legendBoxOn) {
        addLine(out, {lx, lx + wLegend, lx + wLegend, lx, lx},
                {ly, ly, ly + hLegend, ly + hLegend, ly}, kAxisCol,
                keel::max(0.75, 0.75 * uiScale));
    }

    keel::Array<const RenderDataset *> visibleSeries;
    for (const auto &ds : ax.datasets) {
        if (!ds.visible || !ds.handleVisible || ds.kind == RenderChartKind::Text
            || ds.kind == RenderChartKind::ImageIndexed || ds.kind == RenderChartKind::ImageRgb)
            continue;
        visibleSeries.push_back(&ds);
    }

    for (keel::usize k = 0; k < ax.legendLabels.size(); ++k) {
        const keel::f64 ry = ly + padY + rowH * keel::as<keel::f64>(k) + rowH * 0.5;
        const RenderDataset *matched = nullptr;
        for (const RenderDataset *ds : visibleSeries) {
            if (ds->label == ax.legendLabels[k]) { matched = ds; break; }
        }
        if (!matched && k < visibleSeries.size())
            matched = visibleSeries[k];

        RenderRgb c = seriesPalette()[k % seriesPalette().size()];
        RenderLineStyle ls = RenderLineStyle::Solid;
        keel::f64 swLw = keel::max(1.2, 1.4 * ptToPx);
        if (matched) {
            if (matched->hasColor) c = matched->color;
            ls = matched->lineStyle;
            if (matched->lineWidth > 0.0) swLw = keel::max(1.0, matched->lineWidth * ptToPx);
        }
        if (ls != RenderLineStyle::None)
            addLine(out, {lx + padX, lx + padX + swatchW}, {ry, ry}, c, swLw, ls);
        if (matched && !matched->marker.empty()) {
            const keel::f64 msPts = matched->markerSize > 0.0 ? matched->markerSize : 6.0;
            const RenderRgb mkEdge = matched->hasMarkerEdgeColor ? matched->markerEdgeColor : c;
            const bool mkHasFill = matched->hasMarkerFaceColor || matched->markerFaceAuto;
            const RenderRgb mkFill = matched->hasMarkerFaceColor ? matched->markerFaceColor : c;
            addMarker(out, lx + padX + swatchW * 0.5, ry, msPts * ptToPx, mkEdge,
                      matched->marker, mkHasFill, mkFill, matched->markerEdgeNone,
                      keel::max(1.0, swLw));
        }

        Cmd tcmd;
        tcmd.kind = Cmd::Kind::Text;
        tcmd.text = keel::move(decodedLabels[k]);
        tcmd.x = lx + padX + swatchW + gap;
        tcmd.y = ry + lgCapH * 0.36;
        tcmd.fontSize = lgFS;
        tcmd.color = kTextCol;
        tcmd.bold = lgBold;
        tcmd.italic = lgItalic;
        tcmd.fontFamily = keel::String::from(lgFam);
        out.push_back(keel::move(tcmd));
    }
}

keel::Array<Cmd> buildFigureDisplayList(const FigureState &fig, keel::i32 W, keel::i32 H)
{
    keel::Array<Cmd> out;
    const keel::f64 refW = fig.figWidth > 0.0 ? fig.figWidth : 560.0;
    const keel::f64 uiScale = keel::max(0.75, keel::as<keel::f64>(W) / refW);
    const keel::f64 ptToPx = uiScale * (4.0 / 3.0);

    keel::f64 topShift = 0.0;
    if (!fig.superTitle.empty()) {
        const keel::f64 stFS = (fig.superTitleFontSize > 0.0 ? fig.superTitleFontSize : 14.0) * ptToPx;
        const keel::f64 stCapH = fontCapHeightPx(stFS, fig.superTitleBold, fig.superTitleItalic, fig.superTitleFontName);
        keel::f64 stTop = (fig.superTitleFromTiled ? 14.0 : 19.0) * uiScale;
        keel::f64 stX = keel::as<keel::f64>(W) * 0.5;
        if (fig.superTitleFromTiled && !fig.axes.empty()) {
            keel::f64 minL = +keel::kInf, maxR = -keel::kInf;
            keel::f64 minPlotY0 = +keel::kInf;
            keel::f64 maxTopAxTitlePx = 0.0;
            for (const auto &ax : fig.axes) {
                if (ax.hasPosition) {
                    const keel::f64 y0 = (1.0 - ax.posBottom - ax.posHeight) * keel::as<keel::f64>(H);
                    if (y0 < minPlotY0)
                        minPlotY0 = y0;
                    minL = keel::min(minL, ax.posLeft * keel::as<keel::f64>(W));
                    const keel::f64 axR = (ax.posLeft + ax.posWidth) * keel::as<keel::f64>(W);
                    maxR = keel::max(maxR, axR);
                }
            }
            for (const auto &ax : fig.axes) {
                if (!ax.hasPosition)
                    continue;
                const keel::f64 y0 = (1.0 - ax.posBottom - ax.posHeight) * keel::as<keel::f64>(H);
                if (y0 <= minPlotY0 + 4.0 * uiScale) {
                    keel::f64 blk = 0.0;
                    const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
                    const keel::f64 tMult = ax.titleFontSizeMultiplier > 0.0 ? ax.titleFontSizeMultiplier : 1.1;
                    if (!ax.title.empty()) {
                        const keel::f64 tPt = (ax.titleFont.hasCustom && ax.titleFont.sizePt > 0.0)
                                                  ? ax.titleFont.sizePt : (baseFS * tMult);
                        blk += 6.4 * uiScale + tPt * ptToPx * 0.85;
                    }
                    if (!ax.subtitle.empty()) {
                        const keel::f64 sPt = (ax.subtitleFont.hasCustom && ax.subtitleFont.sizePt > 0.0)
                                                  ? ax.subtitleFont.sizePt : (baseFS * tMult);
                        blk += 9.0 * uiScale + sPt * ptToPx * 0.80;
                    }
                    if (blk > maxTopAxTitlePx)
                        maxTopAxTitlePx = blk;
                }
            }
            if (maxR > minL)
                stX = keel::clamp(0.5 * (minL + maxR), keel::as<keel::f64>(W) * 0.45, keel::as<keel::f64>(W) * 0.55);
            if (minPlotY0 < keel::as<keel::f64>(H)) {
                const keel::f64 availTop = minPlotY0 - maxTopAxTitlePx;
                stTop = keel::clamp((availTop - stCapH) * 0.5, 4.0 * uiScale, 14.0 * uiScale);
            }
        }
        addAlignedText(out, fig.superTitle, stX, stTop,
                       stFS, kTextCol, RenderHAlign::Center, TextVAlign::Top, false,
                       fig.superTitleBold, fig.superTitleFontName, fig.superTitleItalic);
        if (!fig.superTitleFromTiled) {
            bool anyNearTop = false;
            for (const auto &ax : fig.axes) {
                if (!ax.hasPosition || (ax.posBottom + ax.posHeight > 0.88)) {
                    anyNearTop = true;
                    break;
                }
            }
            if (anyNearTop)
                topShift = 21.0 * uiScale;
        }
    }

    for (const auto &ax : fig.axes) {
        if (ax.hasPosition) {
            Rect plot{
                ax.posLeft * keel::as<keel::f64>(W),
                (1.0 - ax.posBottom - ax.posHeight) * keel::as<keel::f64>(H),
                (ax.posLeft + ax.posWidth) * keel::as<keel::f64>(W),
                (1.0 - ax.posBottom) * keel::as<keel::f64>(H),
            };
            if (topShift > 0.0) {
                const keel::f64 scaleY = keel::max(1.0, keel::as<keel::f64>(H) - topShift)
                                         / keel::as<keel::f64>(H);
                plot.y0 = topShift + plot.y0 * scaleY;
                plot.y1 = topShift + plot.y1 * scaleY;
            }
            renderCartesianAxes(ax, plot, /*directPlotRect=*/true, uiScale, ptToPx, out);
        } else {
            const Rect box{10.0, 10.0 + topShift,
                           keel::as<keel::f64>(W) - 10.0, keel::as<keel::f64>(H) - 10.0};
            renderCartesianAxes(ax, box, /*directPlotRect=*/false, uiScale, ptToPx, out);
        }
    }

    renderFigureAnnotations(fig, W, H, uiScale, ptToPx, out);
    return out;
}

} // namespace detail
} // namespace numkit::figrender
