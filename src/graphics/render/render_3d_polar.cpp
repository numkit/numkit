// src/graphics/render/render_3d_polar.cpp
//
// Polar axes renderer and orthographic 3-D renderer (surf / mesh / waterfall / plot3).

#include "render/render_internal.hpp"

#include <keel/algo.h>
#include <keel/math.h>

namespace numkit::figrender::detail {

void renderPolarAxes(const RenderAxes &ax, const Rect &plot,
                     keel::f64 uiScale, keel::f64 ptToPx, keel::Array<Cmd> &out)
{
    keel::f64 rlo = 0.0, rhi = 0.0;
    for (const auto &ds : ax.datasets) {
        if (!ds.visible)
            continue;
        for (keel::f64 rv : ds.y) {
            if (keel::is_finite(rv))
                rhi = keel::max(rhi, rv);
        }
    }
    if (ax.hasRLim) {
        rlo = ax.rLo;
        rhi = ax.rHi;
    }
    if (!(rhi > rlo))
        rhi = rlo + 1.0;

    const keel::f64 cx = (plot.x0 + plot.x1) * 0.5;
    const keel::f64 cy = (plot.y0 + plot.y1) * 0.5;
    // Polar circle inscribes the full inner Axes.Position rectangle.
    const keel::f64 R = 0.5 * keel::min(plot.x1 - plot.x0, plot.y1 - plot.y0);
    const keel::f64 theta0 = ax.thetaZeroLocation == "top"    ?  keel::kPi * 0.5
                           : ax.thetaZeroLocation == "left"   ?  keel::kPi
                           : ax.thetaZeroLocation == "bottom" ? -keel::kPi * 0.5
                                                              :  0.0;
    auto polarPt = [&](keel::f64 theta, keel::f64 rho, keel::f64 &px, keel::f64 &py) {
        const keel::f64 rn = keel::max(0.0, (rho - rlo) / (rhi - rlo)) * R;
        const keel::f64 ang = theta0 + (ax.thetaClockwise ? -theta : theta);
        px = cx + rn * keel::cos(ang);
        py = cy - rn * keel::sin(ang);
    };

    const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
    const keel::f64 tickFS = baseFS * 0.9 * ptToPx;
    const keel::f64 gridW = keel::max(1.0, 0.85 * uiScale);
    const keel::f64 rimW = keel::max(1.0, 0.85 * uiScale);

    if (ax.axisVisible) {
        const keel::Array<keel::f64> rticks = !ax.rTicks.empty() ? ax.rTicks.clone() : niceTicks(rlo, rhi, 4);
        for (keel::f64 rv : rticks) {
            if (rv <= rlo || rv >= rhi - 1e-9)
                continue;
            const keel::f64 rn = ((rv - rlo) / (rhi - rlo)) * R;
            keel::Array<keel::f64> rx, ry;
            rx.reserve(97);
            ry.reserve(97);
            for (keel::i32 k = 0; k <= 96; ++k) {
                const keel::f64 a = keel::kTau * keel::as<keel::f64>(k) / 96.0;
                rx.push_back(cx + rn * keel::cos(a));
                ry.push_back(cy - rn * keel::sin(a));
            }
            addLine(out, rx, ry, kGridCol, gridW);
        }

        keel::Array<keel::f64> ox, oy;
        ox.reserve(97);
        oy.reserve(97);
        for (keel::i32 k = 0; k <= 96; ++k) {
            const keel::f64 a = keel::kTau * keel::as<keel::f64>(k) / 96.0;
            ox.push_back(cx + R * keel::cos(a));
            oy.push_back(cy - R * keel::sin(a));
        }
        addLine(out, ox, oy, kGridCol, rimW);

        keel::Array<keel::f64> tticks;
        if (!ax.thetaTicks.empty()) {
            tticks = ax.thetaTicks.clone();
        } else {
            for (keel::i32 d = 0; d < 360; d += 30)
                tticks.push_back(keel::as<keel::f64>(d));
        }
        const keel::f64 labelR = R + 10.0 * uiScale;
        for (keel::usize k = 0; k < tticks.size(); ++k) {
            const keel::f64 deg = tticks[k];
            const keel::f64 rad = deg * (keel::kPi / 180.0);
            const keel::f64 screenAng = theta0 + (ax.thetaClockwise ? -rad : rad);
            const keel::f64 dx = keel::cos(screenAng);
            const keel::f64 dy = -keel::sin(screenAng);
            addLine(out, {cx, cx + R * dx}, {cy, cy + R * dy}, kGridCol, gridW);

            const keel::f64 lx = cx + labelR * dx;
            const keel::f64 ly = cy + labelR * dy;
            const RenderHAlign ha = (dx > 0.2) ? RenderHAlign::Left
                                  : (dx < -0.2) ? RenderHAlign::Right : RenderHAlign::Center;
            const TextVAlign va = (dy > 0.2) ? TextVAlign::Top
                                : (dy < -0.2) ? TextVAlign::Baseline : TextVAlign::Middle;
            const keel::String lab = (k < ax.thetaTickLabels.size())
                                         ? ax.thetaTickLabels[k].clone()
                                         : keel::format("{}\xC2\xB0", tickLabel(deg));
            addAlignedText(out, lab, lx, ly, tickFS, kTextCol, ha, va, false,
                           ax.fontBold, ax.fontName, ax.fontItalic);
        }

        // Draw R-tick labels along 80 deg screen angle (10 deg right of top) by default,
        // or at the user-configured RAxisLocation angle when explicitly specified.
        const keel::f64 rScreenAng = ax.hasRAxisLocation
                                         ? (theta0 + (ax.thetaClockwise ? -1.0 : 1.0)
                                                         * (ax.rAxisLocationDeg * keel::kPi / 180.0))
                                         : (80.0 * keel::kPi / 180.0);
        for (keel::f64 rv : rticks) {
            if (rv <= rlo || rv > rhi + 1e-9)
                continue;
            const keel::f64 rn = ((rv - rlo) / (rhi - rlo)) * R;
            const keel::f64 lx = cx + rn * keel::cos(rScreenAng);
            const keel::f64 ly = cy - rn * keel::sin(rScreenAng);
            addAlignedText(out, tickLabel(rv), lx, ly, tickFS, kTextCol,
                           RenderHAlign::Center, TextVAlign::Middle, false,
                           ax.fontBold, ax.fontName, ax.fontItalic);
        }
    }

    keel::usize pIdx = 0;
    for (const auto &ds : ax.datasets) {
        if (!ds.visible)
            continue;
        const keel::usize n = keel::min(ds.x.size(), ds.y.size());
        if (n == 0)
            continue;
        const RenderRgb col = ds.hasColor ? ds.color : seriesPalette()[pIdx % seriesPalette().size()];
        ++pIdx;
        const keel::f64 lwPts = ds.lineWidth > 0.0 ? ds.lineWidth : 1.2;
        const keel::f64 lw = keel::max(0.75, lwPts * ptToPx);
        const keel::f64 ms = (ds.markerSize > 0.0 ? ds.markerSize : 6.0) * ptToPx;
        const RenderRgb mkEdge = ds.hasMarkerEdgeColor ? ds.markerEdgeColor : col;
        const bool mkHasFill = ds.hasMarkerFaceColor || ds.markerFaceAuto;
        const RenderRgb mkFill = ds.hasMarkerFaceColor ? ds.markerFaceColor : col;

        if (ds.kind == RenderChartKind::Bar) {
            const keel::f64 bw = n > 1 ? keel::abs(ds.x[1] - ds.x[0])
                                       : (keel::kTau / keel::as<keel::f64>(keel::max<keel::usize>(1, n)));
            for (keel::usize k = 0; k < n; ++k) {
                if (!keel::is_finite(ds.x[k]) || !keel::is_finite(ds.y[k]) || ds.y[k] <= rlo)
                    continue;
                keel::Array<keel::f64> wx, wy;
                wx.push_back(cx);
                wy.push_back(cy);
                for (keel::i32 s = 0; s <= 6; ++s) {
                    const keel::f64 th = ds.x[k] - bw * 0.45 + (bw * 0.9 * keel::as<keel::f64>(s)) / 6.0;
                    keel::f64 px = 0.0, py = 0.0;
                    polarPt(th, ds.y[k], px, py);
                    wx.push_back(px);
                    wy.push_back(py);
                }
                addPoly(out, wx, wy, col, true);
            }
        } else if (ds.kind == RenderChartKind::Scatter) {
            for (keel::usize k = 0; k < n; ++k) {
                if (!keel::is_finite(ds.x[k]) || !keel::is_finite(ds.y[k]))
                    continue;
                keel::f64 px = 0.0, py = 0.0;
                polarPt(ds.x[k], ds.y[k], px, py);
                addMarker(out, px, py, ms, mkEdge,
                          ds.marker.empty() ? keel::StringRef("o") : ds.marker.as_ref(),
                          mkHasFill, mkFill, ds.markerEdgeNone, lw);
            }
        } else {
            keel::Array<keel::f64> px, py;
            for (keel::usize k = 0; k < n; ++k) {
                if (keel::is_finite(ds.x[k]) && keel::is_finite(ds.y[k])) {
                    keel::f64 xk = 0.0, yk = 0.0;
                    polarPt(ds.x[k], ds.y[k], xk, yk);
                    px.push_back(xk);
                    py.push_back(yk);
                } else {
                    if (px.size() >= 2)
                        addLine(out, px, py, col, lw, ds.lineStyle);
                    px.clear();
                    py.clear();
                }
            }
            if (px.size() >= 2)
                addLine(out, px, py, col, lw, ds.lineStyle);
            if (!ds.marker.empty()) {
                for (keel::usize k = 0; k < n; ++k) {
                    if (!keel::is_finite(ds.x[k]) || !keel::is_finite(ds.y[k]))
                        continue;
                    keel::f64 xk = 0.0, yk = 0.0;
                    polarPt(ds.x[k], ds.y[k], xk, yk);
                    addMarker(out, xk, yk, ms, mkEdge, ds.marker, mkHasFill, mkFill,
                              ds.markerEdgeNone, lw);
                }
            }
        }
    }

    const Rect circleBox{cx - R, cy - R, cx + R, cy + R};
    const keel::f64 titleAnchorTop = keel::max(18.0 * uiScale, cy - R - 20.0 * uiScale);
    renderTitleAndSubtitle(ax, Rect{cx - R, titleAnchorTop, cx + R, cy + R}, uiScale, ptToPx, out);
    renderLegend(ax, circleBox, uiScale, ptToPx, out);
}

void render3dContent(const RenderAxes &ax, const Rect &plot, keel::f64 uiScale,
                     keel::f64 ptToPx, keel::Array<Cmd> &out)
{
    keel::f64 xlo3 = +keel::kInf, xhi3 = -keel::kInf;
    keel::f64 ylo3 = +keel::kInf, yhi3 = -keel::kInf;
    keel::f64 zlo3 = +keel::kInf, zhi3 = -keel::kInf;
    auto acc = [](keel::f64 &lo, keel::f64 &hi, keel::f64 v) {
        if (!keel::is_finite(v)) return;
        lo = keel::min(lo, v);
        hi = keel::max(hi, v);
    };

    struct SurfGrid {
        const RenderDataset *ds = nullptr;
        keel::Array<keel::f64> gx;
        keel::Array<keel::f64> gy;
        keel::usize r = 0;
        keel::usize c = 0;
    };
    keel::Array<SurfGrid> grids;

    for (const auto &ds : ax.datasets) {
        if (!ds.visible || !is3dDataset(ds))
            continue;
        if (ds.kind == RenderChartKind::Surface || ds.kind == RenderChartKind::Waterfall) {
            if (ds.zRows == 0 || ds.zCols == 0 || ds.z.size() < ds.zRows * ds.zCols)
                continue;
            SurfGrid g;
            g.ds = &ds;
            g.r = ds.zRows;
            g.c = ds.zCols;
            g.gx.reserve(g.c);
            g.gy.reserve(g.r);
            for (keel::usize cc = 0; cc < g.c; ++cc)
                g.gx.push_back(ds.x.empty() ? keel::as<keel::f64>(cc + 1)
                                            : ds.x[keel::min(cc, ds.x.size() - 1)]);
            for (keel::usize rr = 0; rr < g.r; ++rr)
                g.gy.push_back(ds.y.empty() ? keel::as<keel::f64>(rr + 1)
                                            : ds.y[keel::min(rr, ds.y.size() - 1)]);
            for (keel::usize rr = 0; rr < g.r; ++rr)
                for (keel::usize cc = 0; cc < g.c; ++cc) {
                    acc(xlo3, xhi3, g.gx[cc]);
                    acc(ylo3, yhi3, g.gy[rr]);
                    acc(zlo3, zhi3, ds.z[rr * g.c + cc]);
                }
            grids.push_back(keel::move(g));
        } else {
            const keel::usize n = keel::min(keel::min(ds.x.size(), ds.y.size()), ds.z.size());
            for (keel::usize k = 0; k < n; ++k) {
                acc(xlo3, xhi3, ds.x[k]);
                acc(ylo3, yhi3, ds.y[k]);
                acc(zlo3, zhi3, ds.z[k]);
            }
        }
    }

    if (!(xhi3 > xlo3)) { xlo3 = 0.0; xhi3 = 1.0; }
    if (!(yhi3 > ylo3)) { ylo3 = 0.0; yhi3 = 1.0; }
    if (!(zhi3 > zlo3)) { zlo3 = 0.0; zhi3 = 1.0; }
    if (ax.hasXLim) { xlo3 = ax.xLo; xhi3 = ax.xHi; }
    if (ax.hasYLim) { ylo3 = ax.yLo; yhi3 = ax.yHi; }
    if (ax.hasZLim) { zlo3 = ax.zLo; zhi3 = ax.zHi; }

    const keel::f64 clo3 = ax.hasCLim ? ax.cLo : zlo3;
    const keel::f64 chi3 = ax.hasCLim ? ax.cHi : zhi3;
    const keel::f64 cspan = (chi3 > clo3) ? (chi3 - clo3) : 1.0;
    auto zColor = [&](keel::f64 z) -> RenderRgb {
        const keel::f64 zv = keel::is_finite(z) ? z : clo3;
        return sampleColormap((zv - clo3) / cspan, ax.colormapName.as_ref(), ax.customColormap.as_ref());
    };

    // Standard right-handed orthographic camera view(az, el):
    // az=0, el=90 => +X right, +Y up, +Z toward viewer.
    const keel::f64 az = ax.viewAz * (keel::kPi / 180.0);
    const keel::f64 el = ax.viewEl * (keel::kPi / 180.0);
    const keel::f64 sAz = keel::sin(az), cAz = keel::cos(az);
    const keel::f64 sEl = keel::sin(el), cEl = keel::cos(el);
    const keel::f64 ex =  sAz * cEl;
    const keel::f64 ey = -cAz * cEl;
    const keel::f64 ez =  sEl;

    auto norm3 = [](keel::f64 v, keel::f64 lo, keel::f64 hi) noexcept {
        return hi > lo ? (v - lo) / (hi - lo) - 0.5 : 0.0;
    };
    auto proj = [&](keel::f64 x, keel::f64 y, keel::f64 z,
                    keel::f64 &sx, keel::f64 &sy, keel::f64 &depth) noexcept {
        const keel::f64 xn = norm3(x, xlo3, xhi3);
        const keel::f64 yn = norm3(y, ylo3, yhi3);
        const keel::f64 zn = norm3(z, zlo3, zhi3);
        sx    =  xn * cAz + yn * sAz;
        sy    = (-xn * sAz + yn * cAz) * sEl + zn * cEl;
        depth =  xn * ex + yn * ey + zn * ez; // larger => closer to camera
    };

    keel::f64 minSx = +keel::kInf, maxSx = -keel::kInf;
    keel::f64 minSy = +keel::kInf, maxSy = -keel::kInf;
    for (keel::i32 corner = 0; corner < 8; ++corner) {
        keel::f64 sx = 0.0, sy = 0.0, d = 0.0;
        proj((corner & 1) ? xhi3 : xlo3, (corner & 2) ? yhi3 : ylo3,
             (corner & 4) ? zhi3 : zlo3, sx, sy, d);
        minSx = keel::min(minSx, sx); maxSx = keel::max(maxSx, sx);
        minSy = keel::min(minSy, sy); maxSy = keel::max(maxSy, sy);
    }
    const keel::f64 spanX = keel::max(1e-9, maxSx - minSx);
    const keel::f64 spanY = keel::max(1e-9, maxSy - minSy);
    const bool stretchToFill = !ax.hasDataAspectRatio && !ax.hasPlotBoxAspectRatio;
    const keel::f64 scX = (plot.x1 - plot.x0) / spanX;
    const keel::f64 scY = (plot.y1 - plot.y0) / spanY;
    const keel::f64 scUni = keel::min(scX, scY);
    auto PX = [&](keel::f64 sx) noexcept {
        return stretchToFill
                   ? (plot.x0 + (sx - minSx) * scX)
                   : ((plot.x0 + plot.x1) * 0.5 + (sx - (minSx + maxSx) * 0.5) * scUni);
    };
    auto PY = [&](keel::f64 sy) noexcept {
        return stretchToFill
                   ? (plot.y1 - (sy - minSy) * scY)
                   : ((plot.y0 + plot.y1) * 0.5 - (sy - (minSy + maxSy) * 0.5) * scUni);
    };
    auto projPx = [&](keel::f64 x, keel::f64 y, keel::f64 z, keel::f64 &px, keel::f64 &py) noexcept {
        keel::f64 sx = 0.0, sy = 0.0, d = 0.0;
        proj(x, y, z, sx, sy, d);
        px = PX(sx);
        py = PY(sy);
    };

    const keel::f64 plotWPt = (plot.x1 - plot.x0) / keel::max(uiScale, 1e-6);
    const keel::f64 plotHPt = (plot.y1 - plot.y0) / keel::max(uiScale, 1e-6);
    const keel::Array<keel::f64> tx = !ax.xTicks.empty()
                                          ? ax.xTicks.clone()
                                          : niceTicksForAxis(xlo3, xhi3,
                                                             projected3dAxisPt(plotWPt, plotHPt, ax.viewAz, ax.viewEl, 'x'),
                                                             false);
    const keel::Array<keel::f64> ty = !ax.yTicks.empty()
                                          ? ax.yTicks.clone()
                                          : niceTicksForAxis(ylo3, yhi3,
                                                             projected3dAxisPt(plotWPt, plotHPt, ax.viewAz, ax.viewEl, 'y'),
                                                             false);
    const keel::Array<keel::f64> tz = !ax.zTicks.empty()
                                          ? ax.zTicks.clone()
                                          : niceTicksForAxis(zlo3, zhi3,
                                                             projected3dAxisPt(plotWPt, plotHPt, ax.viewAz, ax.viewEl, 'z'),
                                                             false);

    const keel::f64 bx[2] = {xlo3, xhi3};
    const keel::f64 by[2] = {ylo3, yhi3};
    const keel::f64 bz[2] = {zlo3, zhi3};
    const keel::i32 backX = (ex >= 0.0) ? 0 : 1;
    const keel::i32 backY = (ey >= 0.0) ? 0 : 1;
    const keel::i32 backZ = (ez >= 0.0) ? 0 : 1;
    const keel::i32 frontX = 1 - backX;
    const keel::i32 frontY = 1 - backY;
    const keel::i32 frontZ = 1 - backZ;

    // Identify the leftmost (x, y) corner for the vertical Z-axis ruler.
    keel::i32 zCornerX = 0, zCornerY = 0;
    keel::f64 minCornerSx = +keel::kInf;
    for (keel::i32 ix = 0; ix <= 1; ++ix) {
        for (keel::i32 iy = 0; iy <= 1; ++iy) {
            keel::f64 sx = 0.0, sy = 0.0, d = 0.0;
            proj(bx[ix], by[iy], bz[backZ], sx, sy, d);
            if (sx < minCornerSx) {
                minCornerSx = sx;
                zCornerX = ix;
                zCornerY = iy;
            }
        }
    }

    const keel::f64 gridW = keel::max(1.0, 0.85 * uiScale);
    const keel::f64 boxW = keel::max(0.75, ax.lineWidth * uiScale);
    const keel::f64 xEps = (xhi3 - xlo3) * 1e-6;
    const keel::f64 yEps = (yhi3 - ylo3) * 1e-6;
    const keel::f64 zEps = (zhi3 - zlo3) * 1e-6;

    auto add3dSeg = [&](keel::f64 x0, keel::f64 y0, keel::f64 z0,
                        keel::f64 x1, keel::f64 y1, keel::f64 z1,
                        RenderRgb col, keel::f64 w) {
        keel::f64 p0x = 0.0, p0y = 0.0, p1x = 0.0, p1y = 0.0;
        projPx(x0, y0, z0, p0x, p0y);
        projPx(x1, y1, z1, p1x, p1y);
        addLine(out, {p0x, p1x}, {p0y, p1y}, col, w);
    };

    // 1. Back-wall grids & subtle back-wall frame edges (behind 3D geometry).
    if (ax.axisVisible) {
        const bool drawXG = ax.xGrid || ax.gridMajor;
        const bool drawYG = ax.yGrid || ax.gridMajor;
        const bool drawZG = ax.zGrid || ax.gridMajor;

        if (drawXG) {
            for (keel::f64 v : tx) {
                if (v < xlo3 - xEps || v > xhi3 + xEps) continue;
                add3dSeg(v, ylo3, bz[backZ], v, yhi3, bz[backZ], kGridCol, gridW);
                add3dSeg(v, by[backY], zlo3, v, by[backY], zhi3, kGridCol, gridW);
            }
        }
        if (drawYG) {
            for (keel::f64 v : ty) {
                if (v < ylo3 - yEps || v > yhi3 + yEps) continue;
                add3dSeg(xlo3, v, bz[backZ], xhi3, v, bz[backZ], kGridCol, gridW);
                add3dSeg(bx[backX], v, zlo3, bx[backX], v, zhi3, kGridCol, gridW);
            }
        }
        if (drawZG) {
            for (keel::f64 v : tz) {
                if (v < zlo3 - zEps || v > zhi3 + zEps) continue;
                add3dSeg(bx[backX], ylo3, v, bx[backX], yhi3, v, kGridCol, gridW);
                add3dSeg(xlo3, by[backY], v, xhi3, by[backY], v, kGridCol, gridW);
            }
        }

        // Back-wall perimeter edges (light gray when Box='off', dark when Box='on').
        const RenderRgb wallEdgeCol = ax.boxOn ? kAxisCol : kGridCol;
        const keel::f64 wallEdgeW = ax.boxOn ? boxW : gridW;
        // Floor edges
        add3dSeg(xlo3, by[backY], bz[backZ], xhi3, by[backY], bz[backZ], wallEdgeCol, wallEdgeW);
        add3dSeg(bx[backX], ylo3, bz[backZ], bx[backX], yhi3, bz[backZ], wallEdgeCol, wallEdgeW);
        // Back vertical corner and top edges of the 2 vertical back walls
        add3dSeg(bx[backX], by[backY], zlo3, bx[backX], by[backY], zhi3, wallEdgeCol, wallEdgeW);
        add3dSeg(xlo3, by[backY], bz[frontZ], xhi3, by[backY], bz[frontZ], wallEdgeCol, wallEdgeW);
        add3dSeg(bx[backX], ylo3, bz[frontZ], bx[backX], yhi3, bz[frontZ], wallEdgeCol, wallEdgeW);
        // Side vertical edges of the back walls (skip the Z ruler edge, drawn dark below)
        if (!(backX == zCornerX && frontY == zCornerY))
            add3dSeg(bx[backX], by[frontY], zlo3, bx[backX], by[frontY], zhi3, wallEdgeCol, wallEdgeW);
        if (!(frontX == zCornerX && backY == zCornerY))
            add3dSeg(bx[frontX], by[backY], zlo3, bx[frontX], by[backY], zhi3, wallEdgeCol, wallEdgeW);
    }

    // 2. 3D Surfaces, Meshes, and Waterfalls (painter-sorted back-to-front).
    const RenderRgb defaultSurfEdge(38u, 38u, 38u);
    for (const auto &g : grids) {
        if (g.ds->kind == RenderChartKind::Waterfall) {
            for (keel::usize rr = 0; rr < g.r; ++rr) {
                for (keel::usize cc = 0; cc + 1 < g.c; ++cc) {
                    const keel::f64 z0 = g.ds->z[rr * g.c + cc];
                    const keel::f64 z1 = g.ds->z[rr * g.c + cc + 1];
                    if (!keel::is_finite(z0) || !keel::is_finite(z1)) continue;
                    add3dSeg(g.gx[cc], g.gy[rr], z0, g.gx[cc + 1], g.gy[rr], z1, zColor(z0), 1.2 * uiScale);
                }
            }
            continue;
        }
        if (g.r < 2 || g.c < 2)
            continue;
        struct Quad {
            keel::f64 px[4], py[4], qz[4], depth;
            RenderRgb faceCol;
        };
        keel::Array<Quad> quads;
        quads.reserve((g.r - 1) * (g.c - 1));
        for (keel::usize rr = 0; rr + 1 < g.r; ++rr) {
            for (keel::usize cc = 0; cc + 1 < g.c; ++cc) {
                const keel::f64 z00 = g.ds->z[rr * g.c + cc];
                const keel::f64 z10 = g.ds->z[(rr + 1) * g.c + cc];
                const keel::f64 z01 = g.ds->z[rr * g.c + cc + 1];
                const keel::f64 z11 = g.ds->z[(rr + 1) * g.c + cc + 1];
                if (!keel::is_finite(z00) || !keel::is_finite(z10)
                    || !keel::is_finite(z01) || !keel::is_finite(z11))
                    continue;
                const keel::f64 qx[4] = {g.gx[cc], g.gx[cc + 1], g.gx[cc + 1], g.gx[cc]};
                const keel::f64 qy[4] = {g.gy[rr], g.gy[rr], g.gy[rr + 1], g.gy[rr + 1]};
                const keel::f64 qz[4] = {z00, z01, z11, z10};
                Quad q;
                q.depth = 0.0;
                for (keel::i32 k = 0; k < 4; ++k) {
                    keel::f64 sx = 0.0, sy = 0.0, d = 0.0;
                    proj(qx[k], qy[k], qz[k], sx, sy, d);
                    q.px[k] = PX(sx);
                    q.py[k] = PY(sy);
                    q.qz[k] = qz[k];
                    q.depth += d;
                }
                q.depth *= 0.25;
                q.faceCol = g.ds->hasFaceColor ? g.ds->faceColor : zColor(z00);
                quads.push_back(q);
            }
        }
        keel::sort(quads.begin(), quads.end(),
                   [](const Quad &a, const Quad &b) { return a.depth < b.depth; });
        const keel::f64 lwPts = g.ds->lineWidth > 0.0 ? g.ds->lineWidth : 0.5;
        const keel::f64 edgeW = keel::max(0.75, lwPts * ptToPx);
        const RenderRgb fixedEdgeCol = g.ds->hasEdgeColor ? g.ds->edgeColor : defaultSurfEdge;
        for (const auto &q : quads) {
            if (!g.ds->faceNone) {
                addPoly(out, {q.px[0], q.px[1], q.px[2], q.px[3]},
                        {q.py[0], q.py[1], q.py[2], q.py[3]}, q.faceCol, true);
            }
            if (!g.ds->edgeNone) {
                if (g.ds->edgeFlat) {
                    for (keel::i32 e = 0; e < 4; ++e) {
                        const keel::i32 en = (e + 1) & 3;
                        const RenderRgb ec = zColor(0.5 * (q.qz[e] + q.qz[en]));
                        addLine(out, {q.px[e], q.px[en]}, {q.py[e], q.py[en]}, ec, edgeW);
                    }
                } else {
                    addLine(out, {q.px[0], q.px[1], q.px[2], q.px[3], q.px[0]},
                            {q.py[0], q.py[1], q.py[2], q.py[3], q.py[0]},
                            fixedEdgeCol, edgeW);
                }
            }
        }
    }

    // 3. 3D Line / Plot3 curves.
    keel::usize p3Idx = 0;
    for (const auto &ds : ax.datasets) {
        if (!ds.visible || (ds.kind != RenderChartKind::Mesh && ds.kind != RenderChartKind::Plot3))
            continue;
        const keel::usize n = keel::min(keel::min(ds.x.size(), ds.y.size()), ds.z.size());
        const RenderRgb baseCol = ds.hasColor ? ds.color : seriesPalette()[p3Idx % seriesPalette().size()];
        ++p3Idx;
        const keel::f64 lwPts = ds.lineWidth > 0.0 ? ds.lineWidth : 0.5;
        const keel::f64 lw = keel::max(0.75, lwPts * ptToPx);
        if (ds.kind == RenderChartKind::Plot3) {
            keel::Array<keel::f64> lx, ly;
            lx.reserve(n);
            ly.reserve(n);
            for (keel::usize k = 0; k < n; ++k) {
                if (keel::is_finite(ds.x[k]) && keel::is_finite(ds.y[k]) && keel::is_finite(ds.z[k])) {
                    keel::f64 px = 0.0, py = 0.0;
                    projPx(ds.x[k], ds.y[k], ds.z[k], px, py);
                    lx.push_back(px);
                    ly.push_back(py);
                } else {
                    if (lx.size() >= 2)
                        addLine(out, lx, ly, baseCol, lw, ds.lineStyle);
                    lx.clear();
                    ly.clear();
                }
            }
            if (lx.size() >= 2)
                addLine(out, lx, ly, baseCol, lw, ds.lineStyle);
        } else {
            for (keel::usize k = 0; k + 1 < n; ++k) {
                if (!keel::is_finite(ds.x[k]) || !keel::is_finite(ds.y[k]) || !keel::is_finite(ds.z[k])
                    || !keel::is_finite(ds.x[k + 1]) || !keel::is_finite(ds.y[k + 1]) || !keel::is_finite(ds.z[k + 1]))
                    continue;
                add3dSeg(ds.x[k], ds.y[k], ds.z[k], ds.x[k + 1], ds.y[k + 1], ds.z[k + 1], zColor(ds.z[k]), lw);
            }
        }
    }

    // 4. 3D Front Rulers, Tick Marks, Tick Labels, Axis Labels, and Box='on' Front Edges.
    if (ax.axisVisible) {
        const keel::f64 baseFS = ax.fontSize > 0.0 ? ax.fontSize : 10.0;
        const keel::f64 tickFS = baseFS * ptToPx;
        const keel::f64 tickLen = 6.0 * uiScale;
        const keel::f64 tickGap = 5.0 * uiScale;

        auto resolveLblFont = [&](const RenderFontStyle &fs, keel::f64 &szPx,
                                  keel::StringRef &fam, bool &bld, bool &itl) noexcept {
            const keel::f64 pt = (fs.hasCustom && fs.sizePt > 0.0)
                                     ? fs.sizePt
                                     : (baseFS * ax.labelFontSizeMultiplier);
            szPx = pt * ptToPx;
            fam = (fs.hasCustom && !fs.family.empty()) ? fs.family.as_ref() : ax.fontName.as_ref();
            bld = fs.hasCustom ? fs.bold : ax.fontBold;
            itl = fs.hasCustom ? fs.italic : ax.fontItalic;
        };

        // X, Y, Z dark ruler lines
        add3dSeg(xlo3, by[frontY], bz[backZ], xhi3, by[frontY], bz[backZ], kAxisCol, boxW);
        add3dSeg(bx[frontX], ylo3, bz[backZ], bx[frontX], yhi3, bz[backZ], kAxisCol, boxW);
        add3dSeg(bx[zCornerX], by[zCornerY], zlo3, bx[zCornerX], by[zCornerY], zhi3, kAxisCol, boxW);

        if (ax.boxOn) {
            add3dSeg(xlo3, by[frontY], bz[frontZ], xhi3, by[frontY], bz[frontZ], kAxisCol, boxW);
            add3dSeg(bx[frontX], ylo3, bz[frontZ], bx[frontX], yhi3, bz[frontZ], kAxisCol, boxW);
            add3dSeg(bx[frontX], by[frontY], zlo3, bx[frontX], by[frontY], zhi3, kAxisCol, boxW);
        }

        // Compute outward unit screen vectors for X and Y rulers (extending outward from floor).
        auto unitVec = [](keel::f64 ax0, keel::f64 ay0, keel::f64 ax1, keel::f64 ay1,
                          keel::f64 &ux, keel::f64 &uy) noexcept {
            const keel::f64 dx = ax1 - ax0, dy = ay1 - ay0;
            const keel::f64 len = keel::hypot(dx, dy);
            if (len > 1e-9) { ux = dx / len; uy = dy / len; }
            else { ux = 0.0; uy = 1.0; }
        };

        // X ruler ticks & label
        keel::f64 xBackPx = 0.0, xBackPy = 0.0, xFrontPx = 0.0, xFrontPy = 0.0;
        projPx(0.5 * (xlo3 + xhi3), by[backY], bz[backZ], xBackPx, xBackPy);
        projPx(0.5 * (xlo3 + xhi3), by[frontY], bz[backZ], xFrontPx, xFrontPy);
        keel::f64 xux = 0.0, xuy = 1.0;
        unitVec(xBackPx, xBackPy, xFrontPx, xFrontPy, xux, xuy);
        const RenderHAlign xHa = (xux > 0.25) ? RenderHAlign::Left
                               : (xux < -0.25) ? RenderHAlign::Right : RenderHAlign::Center;
        const TextVAlign xVa = (xuy > 0.15) ? TextVAlign::Top
                             : (xuy < -0.15) ? TextVAlign::Baseline : TextVAlign::Middle;
        const keel::f64 xDy = (xuy > 0.0) ? keel::max(xuy * (tickLen + tickGap), 5.0 * uiScale)
                            : (xuy < 0.0) ? keel::min(xuy * (tickLen + tickGap), -5.0 * uiScale) : 0.0;
        for (keel::usize k = 0; k < tx.size(); ++k) {
            const keel::f64 v = tx[k];
            if (v < xlo3 - xEps || v > xhi3 + xEps) continue;
            keel::f64 px = 0.0, py = 0.0;
            projPx(v, by[frontY], bz[backZ], px, py);
            addLine(out, {px, px + xux * tickLen}, {py, py + xuy * tickLen}, kAxisCol, boxW);
            const keel::String lab = (k < ax.xTickLabels.size()) ? ax.xTickLabels[k].clone() : tickLabel(v);
            addAlignedText(out, lab, px + xux * (tickLen + tickGap), py + xDy,
                           tickFS, kTextCol, xHa, xVa, false, ax.fontBold, ax.fontName, ax.fontItalic);
        }
        if (!ax.xlabel.empty()) {
            keel::f64 lFS = 0.0; keel::StringRef lFam; bool lB = false, lI = false;
            resolveLblFont(ax.xlabelFont, lFS, lFam, lB, lI);
            const keel::f64 off = tickLen + tickGap + 36.0 * uiScale;
            addAlignedText(out, ax.xlabel, xFrontPx + xux * off, xFrontPy + xuy * off + 8.0 * uiScale,
                           lFS, kTextCol, RenderHAlign::Center, TextVAlign::Top,
                           false, lB, lFam, lI);
        }

        // Y ruler ticks & label
        keel::f64 yBackPx = 0.0, yBackPy = 0.0, yFrontPx = 0.0, yFrontPy = 0.0;
        projPx(bx[backX], 0.5 * (ylo3 + yhi3), bz[backZ], yBackPx, yBackPy);
        projPx(bx[frontX], 0.5 * (ylo3 + yhi3), bz[backZ], yFrontPx, yFrontPy);
        keel::f64 yux = 0.0, yuy = 1.0;
        unitVec(yBackPx, yBackPy, yFrontPx, yFrontPy, yux, yuy);
        const RenderHAlign yHa = (yux > 0.25) ? RenderHAlign::Left
                               : (yux < -0.25) ? RenderHAlign::Right : RenderHAlign::Center;
        const TextVAlign yVa = (yuy > 0.15) ? TextVAlign::Top
                             : (yuy < -0.15) ? TextVAlign::Baseline : TextVAlign::Middle;
        const keel::f64 yDy = (yuy > 0.0) ? keel::max(yuy * (tickLen + tickGap), 5.0 * uiScale)
                            : (yuy < 0.0) ? keel::min(yuy * (tickLen + tickGap), -5.0 * uiScale) : 0.0;
        for (keel::usize k = 0; k < ty.size(); ++k) {
            const keel::f64 v = ty[k];
            if (v < ylo3 - yEps || v > yhi3 + yEps) continue;
            keel::f64 px = 0.0, py = 0.0;
            projPx(bx[frontX], v, bz[backZ], px, py);
            addLine(out, {px, px + yux * tickLen}, {py, py + yuy * tickLen}, kAxisCol, boxW);
            const keel::String lab = (k < ax.yTickLabels.size()) ? ax.yTickLabels[k].clone() : tickLabel(v);
            addAlignedText(out, lab, px + yux * (tickLen + tickGap), py + yDy,
                           tickFS, kTextCol, yHa, yVa, false, ax.fontBold, ax.fontName, ax.fontItalic);
        }
        if (!ax.ylabel.empty()) {
            keel::f64 lFS = 0.0; keel::StringRef lFam; bool lB = false, lI = false;
            resolveLblFont(ax.ylabelFont, lFS, lFam, lB, lI);
            const keel::f64 off = tickLen + tickGap + 36.0 * uiScale;
            addAlignedText(out, ax.ylabel, yFrontPx + yux * off, yFrontPy + yuy * off + 8.0 * uiScale,
                           lFS, kTextCol, RenderHAlign::Center, TextVAlign::Top,
                           false, lB, lFam, lI);
        }

        // Z ruler ticks & vertical Z-label (leftmost vertical corner).
        // Baseline-anchor Z ticks slightly above each tick line so the bottom Z-tick
        // stays clearly separated from the adjacent X/Y floor corner label below.
        keel::f64 maxZTickW = 0.0;
        keel::f64 zMidX = 0.0, zMidY = 0.0;
        projPx(bx[zCornerX], by[zCornerY], 0.5 * (zlo3 + zhi3), zMidX, zMidY);
        for (keel::usize k = 0; k < tz.size(); ++k) {
            const keel::f64 v = tz[k];
            if (v < zlo3 - zEps || v > zhi3 + zEps) continue;
            keel::f64 px = 0.0, py = 0.0;
            projPx(bx[zCornerX], by[zCornerY], v, px, py);
            addLine(out, {px, px - tickLen}, {py, py}, kAxisCol, boxW);
            const keel::String lab = (k < ax.zTickLabels.size()) ? ax.zTickLabels[k].clone() : tickLabel(v);
            const keel::f64 tw = addAlignedText(out, lab, px - tickLen - tickGap, py - 1.5 * uiScale,
                                                tickFS, kTextCol, RenderHAlign::Right, TextVAlign::Baseline,
                                                false, ax.fontBold, ax.fontName, ax.fontItalic);
            if (tw > maxZTickW) maxZTickW = tw;
        }
        if (!ax.zlabel.empty()) {
            keel::f64 lFS = 0.0; keel::StringRef lFam; bool lB = false, lI = false;
            resolveLblFont(ax.zlabelFont, lFS, lFam, lB, lI);
            addAlignedText(out, ax.zlabel, zMidX - tickLen - tickGap - maxZTickW - 10.0 * uiScale, zMidY,
                           lFS, kTextCol, RenderHAlign::Center, TextVAlign::Baseline,
                           true, lB, lFam, lI);
        }
    }
}

} // namespace numkit::figrender::detail
