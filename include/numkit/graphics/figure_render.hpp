/// @file figure_render.hpp
/// @ingroup group_graphics
///
/// Software figure renderer public API (SVG / EPS / PDF / RGB raster).
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/function.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/graphics/figure_render_state.hpp>

namespace numkit {
namespace figrender {

const keel::u8 *namedPalette(keel::StringRef name, keel::i32 &n);
keel::Array<keel::String> listSystemFonts();

keel::Array<keel::f64> niceTicks(keel::f64 mn, keel::f64 mx, keel::i32 target = 10);
keel::f64 niceTickStepForAxis(keel::f64 mn, keel::f64 mx, keel::f64 axisPt, bool isHorizontal) noexcept;
keel::Array<keel::f64> niceTicksForAxis(keel::f64 mn, keel::f64 mx, keel::f64 axisPt, bool isHorizontal);
keel::f64 projected3dAxisPt(keel::f64 plotWPt, keel::f64 plotHPt,
                            keel::f64 azDeg, keel::f64 elDeg, char axisChar) noexcept;
keel::Array<keel::f64> logTicks(keel::f64 mn, keel::f64 mx);
keel::String tickLabel(keel::f64 v);

using SvgImageEmbedder =
    keel::Function<keel::String(keel::ArrayRef<keel::u8>, keel::i32, keel::i32)>;

keel::String renderFigureSvg(const FigureState &fig, keel::i32 W, keel::i32 H,
                             const SvgImageEmbedder &embed = {});
keel::String renderFigureEps(const FigureState &fig, keel::i32 W, keel::i32 H);
keel::String renderFigurePdf(const FigureState &fig, keel::i32 W, keel::i32 H);
keel::Array<keel::u8> renderFigureRgb(const FigureState &fig, keel::i32 W, keel::i32 H);

} // namespace figrender
} // namespace numkit
