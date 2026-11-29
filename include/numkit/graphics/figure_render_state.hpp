/// @file figure_render_state.hpp
/// @ingroup group_graphics
///
/// Strongly-typed ephemeral render-state DTOs projected directly from
/// GraphicsScene for software figure export (SVG / EPS / PDF / RGB raster).
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/string.h>

namespace numkit {

/// @addtogroup group_graphics
/// @{

struct RenderRgb {
    keel::u8 r = 0u;
    keel::u8 g = 0u;
    keel::u8 b = 0u;

    constexpr RenderRgb() noexcept = default;
    constexpr RenderRgb(keel::u8 rr, keel::u8 gg, keel::u8 bb) noexcept
        : r(rr), g(gg), b(bb) {}
};

enum class RenderChartKind : keel::u8 {
    Line = 0,
    Stairs,
    Stem,
    Scatter,
    Bar,
    Histogram,
    Area,
    ErrorBar,
    Quiver,
    Polygon,
    Surface,
    Mesh,
    Waterfall,
    Plot3,
    Contour,
    ImageIndexed,
    ImageRgb,
    Text,
};

enum class RenderLineStyle : keel::u8 {
    Solid = 0,
    Dashed,
    Dotted,
    DashDot,
    None,
};

enum class RenderHAlign : keel::u8 {
    Left = 0,
    Center,
    Right,
};

struct RenderFontStyle {
    keel::String family;
    keel::f64 sizePt = 0.0; // <= 0 => inherit axes default
    bool bold = false;
    bool italic = false;
    bool hasCustom = false;
};

struct RenderDataset {
    RenderChartKind kind = RenderChartKind::Line;
    bool visible = true;
    bool handleVisible = true;
    bool rightYAxis = false;

    keel::String label;   // DisplayName (chart) or String (Text)

    // Typed numeric coordinate buffers (1-D vectors, or row-major zRows x zCols grid for z)
    keel::Array<keel::f64> x;
    keel::Array<keel::f64> y;
    keel::Array<keel::f64> z;
    keel::usize zRows = 0;
    keel::usize zCols = 0;

    // Optional chart-specific auxiliary numeric vectors
    keel::Array<keel::f64> u;       // Quiver UData
    keel::Array<keel::f64> v;       // Quiver VData
    keel::Array<keel::f64> eNeg;    // ErrorBar YNegativeDelta
    keel::Array<keel::f64> ePos;    // ErrorBar YPositiveDelta
    keel::Array<keel::f64> sizes;   // Scatter SizeData
    keel::Array<keel::f64> cdata;   // Scatter per-point scalar or N*3 RGB CData
    keel::usize cdataCols = 1;      // 1 = scalar colormap values, 3 = direct RGB [0..1]
    keel::Array<keel::f64> levels;  // Contour LevelList

    // Typed line & marker style
    RenderRgb color{0x00, 0x72, 0xbd};
    bool hasColor = false;
    RenderLineStyle lineStyle = RenderLineStyle::Solid;
    keel::f64 lineWidth = 0.0;      // points (0 => default)

    keel::String marker;            // "", "o", "+", "*", ".", "x", "s", "d", ...
    keel::f64 markerSize = 0.0;     // points (0 => default)
    RenderRgb markerFaceColor{0, 0, 0};
    bool hasMarkerFaceColor = false;
    bool markerFaceAuto = false;
    bool markerFaceFlat = false;
    RenderRgb markerEdgeColor{0, 0, 0};
    bool hasMarkerEdgeColor = false;
    bool markerEdgeFlat = false;
    bool markerEdgeNone = false;

    // Bar / Histogram / Patch / Area / Contour / Quiver / Surface styling
    RenderRgb faceColor{0x00, 0x72, 0xbd};
    bool hasFaceColor = false;
    bool faceNone = false;
    RenderRgb edgeColor{0xd9, 0xd9, 0xd9};
    bool hasEdgeColor = false;
    bool edgeNone = false;
    bool edgeFlat = false;
    keel::f64 faceAlpha = 1.0;
    keel::f64 binWidth = 0.0;
    keel::f64 barWidth = 0.8;
    keel::f64 baseValue = 0.0;
    bool barStacked = false;
    bool barHorizontal = false;
    bool contourFilled = false;
    bool quiverAutoScale = true;
    keel::f64 quiverAutoScaleFactor = 0.9;

    // Text annotation properties (kind == RenderChartKind::Text)
    keel::f64 fontSize = 10.0;
    keel::String fontName;
    bool fontBold = false;
    bool fontItalic = false;
    RenderHAlign halign = RenderHAlign::Left;

    // Raster image data (ImageIndexed: col-major 0..254, 255=NaN; ImageRgb: row-major RGBA)
    keel::Array<keel::u8> imagePixels;
    keel::usize imageRows = 0;
    keel::usize imageCols = 0;
    keel::f64 cmin = 0.0;
    keel::f64 cmax = 1.0;
};

struct RenderAxes {
    keel::Array<RenderDataset> datasets;

    // Normalized inner plot rectangle [left, bottom, width, height] in [0, 1]
    bool hasPosition = false;
    keel::f64 posLeft = 0.13;
    keel::f64 posBottom = 0.11;
    keel::f64 posWidth = 0.775;
    keel::f64 posHeight = 0.815;

    bool polar = false;
    bool axisVisible = true;
    bool boxOn = false;
    bool gridMajor = false;
    bool gridMinor = false;
    bool xGrid = false;
    bool yGrid = false;
    bool zGrid = false;

    keel::String title;
    keel::String subtitle;
    keel::String xlabel;
    keel::String ylabel;
    keel::String ylabel2;
    keel::String zlabel;

    // Typed explicit/scene limits
    bool hasXLim = false;  keel::f64 xLo = 0.0, xHi = 1.0;
    bool hasYLim = false;  keel::f64 yLo = 0.0, yHi = 1.0;
    bool hasY2Lim = false; keel::f64 y2Lo = 0.0, y2Hi = 1.0;
    bool hasZLim = false;  keel::f64 zLo = 0.0, zHi = 1.0;
    bool hasRLim = false;  keel::f64 rLo = 0.0, rHi = 1.0;
    bool hasCLim = false;  keel::f64 cLo = 0.0, cHi = 1.0;

    // Typed ticks & labels (empty => auto-generated)
    keel::Array<keel::f64> xTicks;
    keel::Array<keel::f64> yTicks;
    keel::Array<keel::f64> zTicks;
    keel::Array<keel::f64> rTicks;
    keel::Array<keel::f64> thetaTicks;
    keel::Array<keel::String> xTickLabels;
    keel::Array<keel::String> yTickLabels;
    keel::Array<keel::String> zTickLabels;
    keel::Array<keel::String> thetaTickLabels;
    keel::String xTickFormat;
    keel::String yTickFormat;
    keel::f64 xTickRotation = 0.0;
    keel::f64 yTickRotation = 0.0;

    // Axis scale, direction, aspect ratio, dual Y
    bool xLog = false;
    bool yLog = false;
    bool y2Log = false;
    bool xReverse = false;
    bool yReverse = false;
    bool hasDataAspectRatio = false;
    keel::f64 dataAspectX = 1.0;
    keel::f64 dataAspectY = 1.0;
    bool dataAspectExpandLimits = false;
    bool hasPlotBoxAspectRatio = false;
    keel::f64 plotBoxAspectX = 1.0;
    keel::f64 plotBoxAspectY = 1.0;
    bool yyEnabled = false;
    bool hasYLeftColor = false;
    RenderRgb yLeftColor{0x26, 0x26, 0x26};
    bool hasYRightColor = false;
    RenderRgb yRightColor{0x26, 0x26, 0x26};

    // Polar configuration
    bool thetaClockwise = false;
    keel::String thetaZeroLocation; // "right", "top", "left", "bottom"
    bool hasRAxisLocation = false;
    keel::f64 rAxisLocationDeg = 80.0;

    // 3-D camera view & colormap / colorbar
    keel::f64 viewAz = -37.5;
    keel::f64 viewEl = 30.0;
    keel::String colormapName;
    keel::Array<RenderRgb> customColormap;
    keel::String colorbarLocation;
    keel::String colorbarLabel;
    keel::Array<keel::f64> colorbarTicks;
    keel::Array<keel::String> colorbarTickLabels;
    keel::String colorbarTickDirection; // "in" (default), "out", "both", "none"
    keel::f64 colorbarLabelRotation = 90.0;
    bool hasColorbarLabelRotation = false;

    // Typography & axis line width
    keel::f64 fontSize = 10.0;
    bool fontBold = false;
    bool fontItalic = false;
    keel::String fontName;
    keel::f64 titleFontSizeMultiplier = 1.1;
    keel::f64 labelFontSizeMultiplier = 1.1;
    bool titleFontBold = true;
    bool subtitleFontBold = false;
    RenderFontStyle titleFont;
    RenderFontStyle subtitleFont;
    RenderFontStyle xlabelFont;
    RenderFontStyle ylabelFont;
    RenderFontStyle ylabel2Font;
    RenderFontStyle zlabelFont;
    RenderFontStyle legendFont;
    RenderFontStyle colorbarFont;
    RenderFontStyle colorbarLabelFont;
    keel::f64 lineWidth = 0.5;

    // Legend
    keel::Array<keel::String> legendLabels;
    keel::String legendLocation;
    bool legendBoxOn = true;
    bool legendVisible = false;
};

struct RenderAnnotation {
    keel::String type;   // "line", "arrow", "textarrow", "rectangle", "textbox", "ellipse"
    keel::f64 x1 = 0.0;
    keel::f64 y1 = 0.0;
    keel::f64 x2 = 0.0;
    keel::f64 y2 = 0.0;
    keel::String text;
    RenderRgb color{33, 33, 33};
    RenderRgb faceColor{255, 255, 255};
    bool hasFaceColor = false;
    keel::f64 fontSize = 10.0;
    keel::String fontName;
    bool fontBold = false;
    bool fontItalic = false;
};

struct FigureState {
    keel::i32 id = 1;
    keel::f64 figWidth = 560.0;
    keel::f64 figHeight = 420.0;
    RenderRgb bgColor{255, 255, 255};
    keel::String superTitle;
    keel::f64 superTitleFontSize = 14.0;
    bool superTitleBold = false;
    bool superTitleItalic = false;
    keel::String superTitleFontName;
    bool superTitleFromTiled = false;
    keel::Array<RenderAxes> axes;
    keel::Array<RenderAnnotation> annotations;
};

/// @}

} // namespace numkit
