/// @file layout_metrics.hpp
/// Internal single-source-of-truth layout constants and text-metric helpers
/// shared between GraphicsScene layout solvers, scene_render_bridge, and
/// the figure display-list renderer.
#pragma once

#include <keel/algo.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <keel/string.h>

namespace numkit::figrender::detail {

// Defined in render/render_text.cpp (backed by keel::font).
keel::String decodeTexToUtf8(keel::StringRef src);
keel::f64 measureTextWidthPx(keel::StringRef utf8Text, keel::f64 fontSizePx,
                             bool bold = false, bool italic = false,
                             keel::StringRef family = "");
keel::f64 fontCapHeightPx(keel::f64 fontSizePx, bool bold = false,
                          bool italic = false, keel::StringRef family = "");

} // namespace numkit::figrender::detail

namespace numkit::gfx::layout {

// Screen resolution and typography defaults
inline constexpr keel::f64 kScreenDpi = 96.0;
inline constexpr keel::f64 kPtToPx = kScreenDpi / 72.0; // 4/3 px per point
inline constexpr keel::f64 kTiledTitleDefaultPt = 13.0;
inline constexpr keel::f64 kColorBarFontScale = 0.9;

// Axes tick / label spacing (96 DPI screen px)
inline constexpr keel::f64 kAxisTickGapPx = 6.0;
inline constexpr keel::f64 kAxisTitleGapPx = 6.4;

// ColorBar geometry (96 DPI screen px)
inline constexpr keel::f64 kColorBarGapPx = 10.5;
inline constexpr keel::f64 kColorBarThickPx = 16.0;
inline constexpr keel::f64 kColorBarTickLenPx = 3.5;
inline constexpr keel::f64 kColorBarTickTextGapPx = 5.5;
inline constexpr keel::f64 kColorBarLabelGapPx = 5.5;
inline constexpr keel::f64 kColorBarOuterPadPx = 10.5;

// TiledChartLayout breathing room (96 DPI screen px)
inline constexpr keel::f64 kLoosePadExtraPx = 10.67;
inline constexpr keel::f64 kCompactPadExtraPx = 5.33;

/// Decorative insets around an inner plot box in 96-DPI screen pixels.
struct InsetsPx {
    keel::f64 left = 0.0;
    keel::f64 bottom = 0.0;
    keel::f64 right = 0.0;
    keel::f64 top = 0.0;
};

/// Measured decorative insets and east colorbar gap for a single axes node.
struct AxesDecorationMetrics {
    InsetsPx tightInsetPx; // Axes-owned TightInset [L, B, R, T] (ticks, labels, title)
    InsetsPx totalInsetPx; // Including attached outside ColorBar and Legend
    keel::f64 eastColorBarGapPx = kColorBarGapPx;
};

/// Computes horizontal overhang (px) of a single X-tick label past the right
/// edge of an axis of width `axisWidthPx`, where `u` is the tick's normalized
/// position in [0, 1] along the horizontal axis.
inline keel::f64 tickLabelRightOverhangPx(keel::StringRef rawLabel,
                                          keel::f64 u,
                                          keel::f64 axisWidthPx,
                                          keel::f64 fontSizePx,
                                          bool bold,
                                          bool italic,
                                          keel::StringRef fontFamily,
                                          keel::f64 rotDeg)
{
    const keel::String dec = figrender::detail::decodeTexToUtf8(rawLabel);
    const keel::f64 tw = figrender::detail::measureTextWidthPx(
        dec, fontSizePx, bold, italic, fontFamily);
    keel::f64 rightExt = 0.5 * tw;
    if (keel::is_finite(rotDeg) && keel::abs(rotDeg) > 1e-3) {
        const keel::f64 rad = rotDeg * (keel::kPi / 180.0);
        const keel::f64 capH = figrender::detail::fontCapHeightPx(
            fontSizePx, bold, italic, fontFamily);
        rightExt = (rotDeg > 0.0 && rotDeg < 180.0)
                       ? (capH * keel::abs(keel::sin(rad)))
                       : (tw * keel::abs(keel::cos(rad)) + capH * keel::abs(keel::sin(rad)));
    }
    return keel::max(0.0, rightExt - (1.0 - u) * axisWidthPx);
}

/// Returns extra tick-text clearance (px) when ColorBar ticks extend outward.
inline keel::f64 colorBarOutwardTickExtraPx(keel::StringRef tickDir) noexcept
{
    if (tickDir == "out" || tickDir == "both")
        return kColorBarTickLenPx;
    return 0.0;
}

} // namespace numkit::gfx::layout
